program reference_transductive_pipeline_driver
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:dbscan,optics,hdbscan,agglomerative_clustering,spectral_clustering
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:nmf
 use sklearn_frozen,only:frozen_estimator
 use sklearn_feature_composition,only:composition_matrix,feature_union,column_transformer
 use sklearn_transductive_composition,only:fit_transductive_storage
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(pipeline)::model,direct_model
 type(pipeline),target::borrowed_pipeline
 class(*),allocatable,target::borrowed
 type(composition_matrix)::input
 real(dp),allocatable::x(:,:)
 real(dp)::w(36)
 integer::kind,mode,storage,target,operation,weighted,seed,precomputed,ios,i
 integer,allocatable::response(:),trained(:),before(:),direct(:)
 do
  read(*,*,iostat=ios)kind,mode,storage,target,operation,weighted,seed,precomputed
  if(ios/=0)exit
  if(allocated(x))deallocate(x)
  allocate(x(36,merge(36,3,precomputed==1)))
  read(*,*)x;read(*,*)w
  model=pipeline();borrowed_pipeline=pipeline()
  if(allocated(borrowed))deallocate(borrowed)
  if(allocated(input%dense))deallocate(input%dense)
  if(allocated(input%sparse))deallocate(input%sparse)
  if(storage==0)then
   input%dense=x
  else
   input%sparse=csr_from_dense(x)
  endif
  print '(a)','BEGIN';flush(6)
  call build(kind,mode,seed,precomputed,input,model)
  if(mode==4.or.mode==5)before=read_labels(model)
  direct_model=model
  print '(a)','FIT';flush(6)
  call train(model,input,target,operation,weighted==1,w,response)
  trained=read_labels(model)
  direct=direct_fit(direct_model,input,weighted==1,w)
  call require(all(trained==direct),'Pipeline training labels differ from direct native fit')
  if(mode==4.or.mode==5)call require(all(before==trained),'Frozen transductive fit changed borrowed labels')
  print *,model%n_features_in_,model%bridge_kind(),merge(1,0,allocated(model%classes_)),merge(1,0,model%is_fitted()), &
   merge(1,0,model%bridge_supports('fit_predict')),merge(1,0,model%bridge_supports('predict')), &
   merge(1,0,model%bridge_supports('transform')),merge(1,0,model%bridge_supports('score')), &
   merge(1,0,model%bridge_supports('predict_proba')),merge(1,0,model%bridge_supports('score_samples')), &
   merge(1,0,model%bridge_supports('decision_function')),merge(1,0,model%bridge_supports('inverse_transform'))
  print *,trained
  print *,response
  print *,direct
 enddo
contains
 recursive function read_labels(model)result(y)
  class(*),intent(in)::model
  integer,allocatable::y(:)
  select type(model)
  type is(dbscan);y=model%labels_
  type is(optics);y=model%labels_
  type is(hdbscan);y=model%labels_
  type is(agglomerative_clustering);y=model%labels_
  type is(spectral_clustering);y=model%labels_
  type is(pipeline);y=read_labels(model%steps(size(model%steps))%model)
  type is(frozen_estimator);y=read_labels(model%estimator)
  class default;call require(.false.,'Unexpected training-label source')
  end select
 end function
 function prototype(kind,mode,seed,precomputed)result(model)
  integer,intent(in)::kind,mode,seed,precomputed
  class(*),allocatable::model
  integer::variant
  variant=mod(mode+seed,2)
  select case(kind)
  case(1)
   allocate(model,source=dbscan(eps=.5_dp,min_samples=3))
   if(variant==1)then
    select type(model);type is(dbscan);model%metric='manhattan';end select
   endif
  case(2)
   allocate(model,source=optics(min_samples=3,cluster_method='dbscan',eps=.5_dp))
   if(variant==1)then
    select type(model);type is(optics);model%cluster_method='xi';model%eps=-1;end select
   endif
  case(3)
   allocate(model,source=hdbscan(min_samples=3,min_cluster_size=3))
   if(variant==1)then
    select type(model);type is(hdbscan);model%cluster_selection_method='leaf';end select
   endif
  case(4)
   allocate(model,source=agglomerative_clustering(n_clusters=3))
   if(variant==1)then
    select type(model);type is(agglomerative_clustering);model%linkage='average';end select
   endif
  case(5)
   allocate(model,source=spectral_clustering(n_clusters=3,n_init=1,random_state=seed,eigen_solver='arpack'))
   select type(model)
   type is(spectral_clustering)
    select case(mod(mode+seed,3))
    case(1);model%assign_labels='cluster_qr'
    case(2);model%assign_labels='discretize'
    end select
   end select
  end select
  if(precomputed==1)then
   select type(model)
   type is(dbscan);model%metric='precomputed'
   type is(optics);model%metric='precomputed'
   type is(hdbscan);model%metric='precomputed'
   type is(agglomerative_clustering);model%metric='precomputed';model%linkage='average'
   type is(spectral_clustering);model%affinity='precomputed'
   end select
  endif
 end function
 recursive subroutine build(kind,mode,seed,precomputed,input,model)
  integer,intent(in)::kind,mode,seed,precomputed
  type(composition_matrix),intent(in)::input
  type(pipeline),intent(out)::model
  class(*),allocatable::tail
  type(standard_scaler)::scale
  type(feature_union)::joined
  type(column_transformer)::columns
  type(frozen_estimator)::frozen
  integer::n
  tail=prototype(kind,mode,seed,precomputed);scale%with_mean=.false.
  if(mode==2.or.mode==5)then
   ! Keep the same final estimator controls as this outer layout.
   call build(kind,1,seed,precomputed,input,borrowed_pipeline)
   if(allocated(borrowed_pipeline%steps(2)%model))deallocate(borrowed_pipeline%steps(2)%model)
   allocate(borrowed_pipeline%steps(2)%model,source=tail)
   allocate(model%steps(1));model%steps(1)%name='inner'
   if(mode==2)then
    allocate(model%steps(1)%model,source=borrowed_pipeline)
   else
    call train(borrowed_pipeline,input,0,0,.false.,w,response)
    call frozen%set_params(borrowed_pipeline);allocate(model%steps(1)%model,source=frozen)
   endif
   return
  endif
  if(mode==4)then
   allocate(borrowed,source=tail);call fit_transductive_storage(borrowed,input)
   call frozen%set_params(borrowed);tail=frozen
  endif
  n=1;if(any(mode==[1,3,6,7]))n=2
  allocate(model%steps(n));model%steps(n)%name='cluster';allocate(model%steps(n)%model,source=tail)
  if(n==1)return
  model%steps(1)%name='features'
  select case(mode)
  case(1);allocate(model%steps(1)%model,source=scale)
  case(3);allocate(model%steps(1)%model,source=nmf(n_components=2,solver='cd',init='random',random_state=seed,max_iter=1,tol=0._dp))
  case(6)
   allocate(joined%transformer_list(2));joined%transformer_list(1)%name='scale';joined%transformer_list(2)%name='raw'
   allocate(joined%transformer_list(1)%model,source=scale);joined%transformer_list(2)%action='passthrough'
   allocate(model%steps(1)%model,source=joined)
  case(7)
   allocate(columns%transformers(1));columns%transformers(1)%name='scale';columns%transformers(1)%columns=[1,2]
   allocate(columns%transformers(1)%model,source=scale);columns%remainder%action='passthrough'
   allocate(model%steps(1)%model,source=columns)
  end select
 end subroutine
 recursive function direct_fit(model,input,weighted,w)result(y)
  type(pipeline),intent(inout)::model
  type(composition_matrix),intent(in)::input
  logical,intent(in)::weighted
  real(dp),intent(in)::w(:)
  integer,allocatable::y(:)
  type(pipeline)::prefix
  type(composition_matrix)::transformed
  real(dp),allocatable::weights(:)
  integer::n
  n=size(model%steps)
  select type(tail=>model%steps(n)%model)
  type is(frozen_estimator);y=read_labels(tail);return
  type is(pipeline);y=direct_fit(tail,input,weighted,w);return
  end select
  if(n>1)then
   allocate(prefix%steps(n-1),source=model%steps(:n-1))
   if(allocated(input%dense))then
    transformed=prefix%fit_transform_mixed(input%dense)
   else
    transformed=prefix%fit_transform_mixed(input%sparse)
   endif
  else
   transformed=input
  endif
  if(weighted)weights=w
  select type(tail=>model%steps(n)%model)
  type is(dbscan)
   if(allocated(transformed%dense))then
    y=tail%fit_predict(transformed%dense,weights)
   else
    y=tail%fit_predict(transformed%sparse,weights)
   endif
  type is(optics)
   if(allocated(transformed%dense))then
    y=tail%fit_predict(transformed%dense)
   else
    y=tail%fit_predict(transformed%sparse)
   endif
  type is(hdbscan)
   if(allocated(transformed%dense))then
    y=tail%fit_predict(transformed%dense)
   else
    y=tail%fit_predict(transformed%sparse)
   endif
  type is(agglomerative_clustering)
   y=tail%fit_predict(transformed%dense)
  type is(spectral_clustering)
   if(allocated(transformed%dense))then
    y=tail%fit_predict(transformed%dense)
   else
    y=tail%fit_predict(transformed%sparse)
   endif
  class default;call require(.false.,'Unexpected direct-fit clusterer')
  end select
 end function
 subroutine train(model,input,target,operation,weighted,w,response)
  type(pipeline),intent(inout)::model
  type(composition_matrix),intent(in)::input
  integer,intent(in)::target,operation
  logical,intent(in)::weighted
  real(dp),intent(in)::w(:)
  integer,allocatable,intent(out)::response(:)
  real(dp),allocatable::weights(:)
  if(weighted)weights=w
  allocate(response(0))
  if(allocated(input%dense))then
   select case(target)
   case(0)
    if(operation==0)then
     call model%fit(input%dense,sample_weight=weights)
    else
     response=model%fit_predict(input%dense,sample_weight=weights)
    endif
   case(1)
    if(operation==0)then
     call model%fit(input%dense,spread(1._dp,1,2),sample_weight=weights)
    else
     response=model%fit_predict(input%dense,spread(1._dp,1,2),sample_weight=weights)
    endif
   case(2)
    if(operation==0)then
     call model%fit(input%dense,spread(spread(1,1,2),2,2),sample_weight=weights)
    else
     response=model%fit_predict(input%dense,spread(spread(1,1,2),2,2),sample_weight=weights)
    endif
   end select
  else
   select case(target)
   case(0)
    if(operation==0)then
     call model%fit(input%sparse,sample_weight=weights)
    else
     response=model%fit_predict(input%sparse,sample_weight=weights)
    endif
   case(1)
    if(operation==0)then
     call model%fit(input%sparse,spread(1._dp,1,2),sample_weight=weights)
    else
     response=model%fit_predict(input%sparse,spread(1._dp,1,2),sample_weight=weights)
    endif
   case(2)
    if(operation==0)then
     call model%fit(input%sparse,spread(spread(1,1,2),2,2),sample_weight=weights)
    else
     response=model%fit_predict(input%sparse,spread(spread(1,1,2),2,2),sample_weight=weights)
    endif
   end select
  endif
 end subroutine
end program
