program reference_sequential_stateful_driver
 use sklearn_common,only:dp
 use sklearn_sequential_selection,only:sequential_feature_selector
 use sklearn_pipeline,only:pipeline
 use sklearn_frozen,only:frozen_estimator
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_density,only:kernel_density
 use sklearn_cluster,only:kmeans
 use sklearn_decomposition,only:pca
 use sklearn_linear_model,only:ridge
 use sklearn_sparse,only:csr_from_dense
 use sklearn_csc,only:csc_from_csr
 use sklearn_model_selection,only:kfold
 implicit none
 type(sequential_feature_selector)::outer,inner
 type(pipeline)::base,container
 type(frozen_estimator)::frozen
 type(iterative_imputer)::imputer
 type(standard_scaler)::scaler
 type(kernel_density),target::density
 type(kmeans)::cluster
 type(pca)::projection
 type(ridge)::reg
 type(kfold)::splitter
 real(dp)::x(24,4),y(24),w(24)
 real(dp),allocatable::fit_weight(:),score_weight(:),query_weight(:),samples(:),mapped(:,:),inverse(:,:)
 integer::kind,seed,prefix,backward,storage,scorer,target,weighted,i,j,u
 logical,allocatable::mask(:)
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)kind,seed,prefix,backward,storage,scorer,target,weighted;close(u)
 do i=1,24
  do j=1,4
   x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp)
  end do
 end do
 y=3*x(:,2)-x(:,4);w=[(1._dp+.1_dp*mod(i,7),i=1,24)]
 if(prefix>0.and.kind<3)then
  do i=1,24
   if(mod(i,4)==0)x(i,1)=-99
   if(mod(i,5)==0)x(i,3)=-99
  end do
 endif
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
 imputer%sample_posterior=prefix==2;imputer%random_state=seed
 density%bandwidth=.7_dp
 cluster%n_clusters=2;cluster%n_init=1;cluster%max_iter=30;cluster%random_state=seed
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 projection%svd_solver='full'
 inner%cv=2;inner%n_features_to_select=1
 splitter%n_splits=2;outer%cv_splits=splitter%split(24)
 allocate(base%steps(2));base%steps(1)%name='prefix';base%steps(2)%name='tail'
 if(kind>=3)then
  if(kind==3)then
   allocate(inner%estimator,source=reg)
  else
   allocate(inner%estimator,source=density)
  endif
  allocate(base%steps(1)%model,source=inner)
 else if(prefix==0)then
  scaler%with_mean=.false.;allocate(base%steps(1)%model,source=scaler)
 else
  allocate(base%steps(1)%model,source=imputer)
 endif
 select case(kind)
 case(0,4);allocate(base%steps(2)%model,source=density)
 case(1);allocate(base%steps(2)%model,source=cluster)
 case(2);allocate(base%steps(2)%model,source=projection)
 case(3);allocate(base%steps(2)%model,source=reg)
 end select
 if(mod(seed+prefix+target,2)==0)then
  allocate(container%steps(1));container%steps(1)%name='inner';allocate(container%steps(1)%model,source=base)
  allocate(outer%estimator,source=container)
 else
  allocate(outer%estimator,source=base)
 endif
 outer%n_features_to_select=2;outer%cv=2
 if(backward==1)outer%direction='backward'
 if(scorer==1)outer%scoring='neg_mean_squared_error'
 if(scorer==2)outer%scoring='adjusted_rand_score'
 if(target==2)y=real(merge(1,0,y>0),dp)
 if(weighted>0)fit_weight=w
 if(weighted==1)score_weight=w
 select case(storage)
 case(0)
  if(target==0)then
   call outer%fit(x,sample_weight=fit_weight,cv_sample_weight=score_weight)
  else
   call outer%fit(x,y,sample_weight=fit_weight,cv_sample_weight=score_weight)
  endif
 case(1)
  if(target==0)then
   call outer%fit(csr_from_dense(x),sample_weight=fit_weight,cv_sample_weight=score_weight)
  else
   call outer%fit(csr_from_dense(x),y,sample_weight=fit_weight,cv_sample_weight=score_weight)
  endif
 case(2)
  if(target==0)then
   call outer%fit(csc_from_csr(csr_from_dense(x)),sample_weight=fit_weight,cv_sample_weight=score_weight)
  else
   call outer%fit(csc_from_csr(csr_from_dense(x)),y,sample_weight=fit_weight,cv_sample_weight=score_weight)
  endif
 end select
 mask=outer%get_support();mapped=outer%transform(x(:7,:));inverse=outer%inverse_transform(mapped)
 write(*,'(*(i0,1x))')merge(1,0,mask),outer%get_support_indices()-1,outer%n_features_in_,outer%n_features_to_select_
 write(*,'(*(es25.16e3,1x))')mapped,inverse
 ! Public scoring/samples are compared separately from the selector's public mask.
 if(kind==3)then
  call base%fit(x,y,sample_weight=fit_weight)
 else
  call base%bridge_fit_unsupervised(dense_input(x),fit_weight)
 endif
 if(allocated(score_weight))query_weight=score_weight(:7)
 block
  real(dp)::value
  if(kind==3)then
   value=base%score_mutable(x(:7,:),y(:7),query_weight)
  else
   value=base%bridge_score_mutable(dense_input(x(:7,:)),sample_weight=query_weight)
  endif
  write(*,'(*(es25.16e3,1x))')value
 end block
 if(kind==0.or.kind==2.or.kind==4)then
  samples=base%score_samples_mutable(x(:7,:));write(*,'(*(es25.16e3,1x))')samples
 endif
 if(kind==0)then
  call density%fit(x);frozen%estimator=>density
  call frozen%bridge_fit_unsupervised(dense_input(x),w)
  samples=frozen%score_samples_mutable(x(:7,:));write(*,'(*(es25.16e3,1x))')samples
 endif
contains
 function dense_input(values)result(input)
  use sklearn_feature_storage,only:composition_matrix
  real(dp),intent(in)::values(:,:)
  type(composition_matrix)::input
  input%dense=values
 end function
end program
