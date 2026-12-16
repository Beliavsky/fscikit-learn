program reference_manifold_csc
 use sklearn_common,only:dp
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_kernel_pca,only:kernel_pca
 use sklearn_manifold,only:isomap
 use sklearn_tsne,only:tsne
 use sklearn_spectral,only:spectral_embedding
 use sklearn_cluster,only:spectral_clustering
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(kernel_pca)::kp,empty_kp
 type(isomap)::im,empty_im
 type(tsne)::ts,empty_ts
 type(spectral_embedding)::se,empty_se
 type(spectral_clustering)::sc,empty_sc
 type(csc_matrix)::columns,qcolumns,saved,qsaved
 type(csr_matrix)::rows,qrows
 type(legacy_random_state),target::rng
 real(dp),allocatable::x(:,:),q(:,:),z(:,:),projection(:,:)
 integer,allocatable::labels(:)
 real(dp)::v,tail(8)
 integer::n,p,m,kind,variant,solver,entry,storage,train,query,borrow,i,j,ios
 character(16)::algorithm
 do
  read(*,*,iostat=ios)n,p,m,kind,variant,solver,entry,storage,train,query,borrow
  if(ios/=0)exit
  allocate(x(n,p),q(m,p));do i=1,n;read(*,*)x(i,:);end do;do i=1,m;read(*,*)q(i,:);end do
  columns=make_columns(x,storage);qcolumns=make_columns(q,storage);saved=columns;qsaved=qcolumns
  rows=csr_from_csc(columns);qrows=csr_from_csc(qcolumns)
  call rng%seed(42);if(borrow==1)v=rng%normal()
  algorithm='dense';if(solver==1)algorithm='arpack';if(solver==2)algorithm='randomized'
  if(kind>=3.and.solver==2)algorithm='lobpcg'
  select case(kind)
  case(0)
   kp=empty_kp;kp%n_components=2;kp%eigen_solver=algorithm;kp%random_state=42;kp%gamma=.4_dp
   kp%kernel='rbf';if(variant==1)kp%kernel='linear';if(variant==2)kp%kernel='poly';if(variant==3)kp%kernel='precomputed'
   if(train==0)then
    if(entry==0)then;call kp%fit(x,stream());z=kp%transform(x);else;z=kp%fit_transform(x,stream());end if
   else if(train==1)then
    if(entry==0)then;call kp%fit(rows,stream());z=kp%transform(rows);else;z=kp%fit_transform(rows,stream());end if
   else
    if(entry==0)then;call kp%fit(columns,stream());z=kp%transform(columns);else;z=kp%fit_transform(columns,stream());end if
   end if
   if(query==0)then;projection=kp%transform(q);else if(query==1)then;projection=kp%transform(qrows);else;projection=kp%transform(qcolumns);end if
   write(*,'(*(es26.17e3,1x))')kp%eigenvalues_
  case(1)
   im=empty_im;im%n_neighbors=4;im%eigen_solver=algorithm;im%metric='euclidean';if(variant==1)then;im%metric='minkowski';im%metric_params%p=1;end if
   if(variant==2)im%metric='precomputed'
   if(train==0)then
    if(entry==0)then;call im%fit(x,stream());z=im%transform(x);else;z=im%fit_transform(x,stream());end if
   else if(train==1)then
    if(entry==0)then;call im%fit(rows,stream());z=im%transform(rows);else;z=im%fit_transform(rows,stream());end if
   else
    if(entry==0)then;call im%fit(columns,stream());z=im%transform(columns);else;z=im%fit_transform(columns,stream());end if
   end if
   if(query==0)then;projection=im%transform(q);else if(query==1)then;projection=im%transform(qrows);else;projection=im%transform(qcolumns);end if
   write(*,'(*(es26.17e3,1x))')im%dist_matrix_
  case(2)
   ts=empty_ts;ts%method='exact';if(solver==1)ts%method='barnes_hut'
   ts%init='random';ts%perplexity=2.5_dp;ts%early_exaggeration=1;ts%learning_rate=.1_dp;ts%min_grad_norm=1;ts%max_iter=300;ts%random_state=42
   if(variant==1.or.variant==2)then;ts%metric='minkowski';ts%metric_params%p=3-variant;end if
   if(variant==3)ts%metric='precomputed'
   if(train==0)then
    if(entry==0)then;call ts%fit(x,random_state=stream());z=ts%embedding_;else;z=ts%fit_transform(x,random_state=stream());end if
   else if(train==1)then
    if(entry==0)then;call ts%fit(rows,random_state=stream());z=ts%embedding_;else;z=ts%fit_transform(rows,random_state=stream());end if
   else
    if(entry==0)then;call ts%fit(columns,random_state=stream());z=ts%embedding_;else;z=ts%fit_transform(columns,random_state=stream());end if
   end if
   allocate(projection(0,0));write(*,'(*(es26.17e3,1x))')real(ts%n_iter_,dp),ts%kl_divergence_
  case(3)
   se=empty_se;se%affinity='rbf';se%gamma=.4_dp;se%eigen_solver=algorithm;se%random_state=42;se%eigen_tol=1.e-10_dp
   if(variant==1)se%affinity='nearest_neighbors'
   if(variant==2)se%affinity='precomputed'
   if(entry==2)then
    if(borrow==1)then;z=spectral_embedding(columns,n_components=2,eigen_solver=algorithm,eigen_tol=1.e-10_dp,random_state=rng)
    else;z=spectral_embedding(columns,n_components=2,eigen_solver=algorithm,eigen_tol=1.e-10_dp,random_state=42);end if
   else if(train==0)then
    if(entry==0)then;call se%fit(x,stream());z=se%embedding_;else;z=se%fit_transform(x,stream());end if
   else if(train==1)then
    if(entry==0)then;call se%fit(rows,stream());z=se%embedding_;else;z=se%fit_transform(rows,stream());end if
   else
    if(entry==0)then;call se%fit(columns,stream());z=se%embedding_;else;z=se%fit_transform(columns,stream());end if
   end if
   allocate(projection(0,0));write(*,*)
  case(4)
   sc=empty_sc;sc%affinity='rbf';sc%gamma=.4_dp;sc%n_clusters=3;sc%n_init=3;sc%random_state=42;sc%eigen_solver=algorithm;sc%eigen_tol=1.e-10_dp
   sc%assign_labels='cluster_qr';if(variant==1)sc%assign_labels='discretize';if(variant==2)sc%affinity='precomputed'
   if(entry==2)then
    if(borrow==1)then;labels=spectral_clustering(columns,n_clusters=3,n_init=3,eigen_solver=algorithm,eigen_tol=1.e-10_dp,assign_labels=sc%assign_labels,random_state=rng)
    else;labels=spectral_clustering(columns,n_clusters=3,n_init=3,eigen_solver=algorithm,eigen_tol=1.e-10_dp,assign_labels=sc%assign_labels,random_state=42);end if
   else if(train==0)then
    if(entry==0)then;call sc%fit(x,stream());labels=sc%labels_;else;labels=sc%fit_predict(x,stream());end if
   else if(train==1)then
    if(entry==0)then;call sc%fit(rows,stream());labels=sc%labels_;else;labels=sc%fit_predict(rows,stream());end if
   else
    if(entry==0)then;call sc%fit(columns,stream());labels=sc%labels_;else;labels=sc%fit_predict(columns,stream());end if
   end if
   allocate(z(n,1),projection(0,0));z(:,1)=labels;write(*,*)
  end select
  write(*,'(*(i0,1x))')shape(z),shape(projection)
  write(*,'(*(es26.17e3,1x))')z
  write(*,'(*(es26.17e3,1x))')projection
  do j=1,8;tail(j)=rng%normal();end do;write(*,'(*(es26.17e3,1x))')tail
  do j=1,8;tail(j)=rng%uniform();end do;write(*,'(*(es26.17e3,1x))')tail
  write(*,'(*(i0,1x))')(rng%raw_uint32(),j=1,8)
  write(*,'(i0)')merge(1,0,all(columns%indices==saved%indices).and.all(columns%indptr==saved%indptr).and.all(transfer(columns%data,[0_int64],size(columns%data))==transfer(saved%data,[0_int64],size(saved%data))).and.all(qcolumns%indices==qsaved%indices).and.all(transfer(qcolumns%data,[0_int64],size(qcolumns%data))==transfer(qsaved%data,[0_int64],size(qsaved%data))))
  deallocate(x,q,z,projection)
 end do
contains
 function stream()result(state)
  type(legacy_random_state),pointer::state
  nullify(state);if(borrow==1)state=>rng
 end function
 function make_columns(a,mode)result(c)
  real(dp),intent(in)::a(:,:)
  integer,intent(in)::mode
  type(csc_matrix)::c
  integer::i,j,k,t,mult
  mult=1;if(mode>0)mult=3
  c%n_rows=size(a,1);c%n_cols=size(a,2)
  allocate(c%indptr(c%n_cols+1),c%indices(mult*size(a)+1),c%data(mult*size(a)+1));k=1;c%indptr(1)=1
  do j=1,c%n_cols
   do t=1,c%n_rows
    i=t;if(mode>0)i=c%n_rows-t+1
    c%indices(k)=i;c%data(k)=a(i,j)
    if(mode>0)then
     c%indices(k+1:k+2)=i;c%data(k+1:k+2)=0
     if(mode==2)then;c%data(k)=.6_dp*a(i,j);c%data(k+1)=.4_dp*a(i,j);end if
    end if
    k=k+mult
   end do
   c%indptr(j+1)=k
  end do
  c%indices(k)=1;c%data(k)=ieee_value(0._dp,ieee_quiet_nan)
 end function
end program
