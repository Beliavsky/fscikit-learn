program reference_kmeans_pipeline_driver
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:kmeans,mini_batch_kmeans,bisecting_kmeans
 use sklearn_kmeans_composition,only:fit_kmeans_storage
 use sklearn_feature_extraction,only:feature_string
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:nmf
 use sklearn_feature_composition,only:feature_union,column_transformer,model_unsupervised_score
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_function_transformer,only:function_transformer
 use sklearn_frozen,only:frozen_estimator
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(pipeline)::model
 class(*),allocatable,target::reference
 type(csr_matrix)::sx,sq
 type(composition_matrix)::probe,mapped
 type(feature_string),allocatable::names(:)
 real(dp),allocatable::x(:,:),q(:,:),distance(:,:),real_labels(:),extra(:,:),w(:),qw(:)
 integer,allocatable::training(:),labels(:),train_query(:)
 real(dp)::value,before
 integer::kind,mode,seed,storage,target,operation,weighted,ios,i
 do
  read(*,*,iostat=ios)kind,mode,seed,storage,target,operation,weighted
  if(ios<0)exit
  call require(ios==0,'invalid mixture Pipeline request')
  probe=composition_matrix();mapped=composition_matrix()
  allocate(x(48,3),q(5,3),w(48),qw(5));read(*,*)x;read(*,*)q;read(*,*)w;read(*,*)qw
  sx=csr_from_dense(x);sq=csr_from_dense(q)
  call build(model,kind,mode,seed,x,storage,reference)
  if(allocated(reference))then
   if(storage==1)then
    probe%sparse=sq
   else
    probe%dense=q
   end if
   before=model_unsupervised_score(reference,probe,qw)
  end if
  if(storage==0)then
   select case(operation)
   case(0)
    select case(target)
    case(0)
     if(weighted==0)then
      call model%fit(x)
     else
      call model%fit(x,sample_weight=w)
     end if
    case(1)
     if(weighted==0)then
      call model%fit(x,spread(1._dp,1,48))
     else
      call model%fit(x,spread(1._dp,1,48),sample_weight=w)
     end if
    case(4)
     if(weighted==0)then
      call model%fit(x,spread(spread(1,1,48),2,2))
     else
      call model%fit(x,spread(spread(1,1,48),2,2),sample_weight=w)
     end if
    end select
   case(1)
    select case(target)
    case(0)
     if(weighted==0)then
      training=model%fit_predict(x)
     else
      training=model%fit_predict(x,sample_weight=w)
     end if
    case(1)
     if(weighted==0)then
      training=model%fit_predict(x,spread(1._dp,1,48))
     else
      training=model%fit_predict(x,spread(1._dp,1,48),sample_weight=w)
     end if
    case(4)
     if(weighted==0)then
      training=model%fit_predict(x,spread(spread(1,1,48),2,2))
     else
      training=model%fit_predict(x,spread(spread(1,1,48),2,2),sample_weight=w)
     end if
    end select
   case(2)
    select case(target)
    case(0)
     if(weighted==0)then
      mapped=model%fit_transform_mixed(x)
     else
      mapped=model%fit_transform_mixed(x,sample_weight=w)
     end if
    case(1)
     if(weighted==0)then
      mapped=model%fit_transform_mixed(x,spread(1._dp,1,48))
     else
      mapped=model%fit_transform_mixed(x,spread(1._dp,1,48),sample_weight=w)
     end if
    case(4)
     if(weighted==0)then
      mapped=model%fit_transform_mixed(x,spread(spread(1,1,48),2,2))
     else
      mapped=model%fit_transform_mixed(x,spread(spread(1,1,48),2,2),sample_weight=w)
     end if
    end select
   end select
  else
   select case(operation)
   case(0)
    select case(target)
    case(0)
     if(weighted==0)then
      call model%fit(sx)
     else
      call model%fit(sx,sample_weight=w)
     end if
    case(1)
     if(weighted==0)then
      call model%fit(sx,spread(1._dp,1,48))
     else
      call model%fit(sx,spread(1._dp,1,48),sample_weight=w)
     end if
    case(4)
     if(weighted==0)then
      call model%fit(sx,spread(spread(1,1,48),2,2))
     else
      call model%fit(sx,spread(spread(1,1,48),2,2),sample_weight=w)
     end if
    end select
   case(1)
    select case(target)
    case(0)
     if(weighted==0)then
      training=model%fit_predict(sx)
     else
      training=model%fit_predict(sx,sample_weight=w)
     end if
    case(1)
     if(weighted==0)then
      training=model%fit_predict(sx,spread(1._dp,1,48))
     else
      training=model%fit_predict(sx,spread(1._dp,1,48),sample_weight=w)
     end if
    case(4)
     if(weighted==0)then
      training=model%fit_predict(sx,spread(spread(1,1,48),2,2))
     else
      training=model%fit_predict(sx,spread(spread(1,1,48),2,2),sample_weight=w)
     end if
    end select
   case(2)
    select case(target)
    case(0)
     if(weighted==0)then
      mapped=model%fit_transform_mixed(sx)
     else
      mapped=model%fit_transform_mixed(sx,sample_weight=w)
     end if
    case(1)
     if(weighted==0)then
      mapped=model%fit_transform_mixed(sx,spread(1._dp,1,48))
     else
      mapped=model%fit_transform_mixed(sx,spread(1._dp,1,48),sample_weight=w)
     end if
    case(4)
     if(weighted==0)then
      mapped=model%fit_transform_mixed(sx,spread(spread(1,1,48),2,2))
     else
      mapped=model%fit_transform_mixed(sx,spread(spread(1,1,48),2,2),sample_weight=w)
     end if
    end select
   end select
  end if
  if(allocated(reference))call require(model_unsupervised_score(reference,probe,qw)==before,'Frozen clustering reference unchanged')
  if(operation==2)extra=mapped%dense
  print '(a)','FIT'
  print *,model%n_features_in_,model%bridge_kind(),merge(1,0,allocated(model%classes_)), &
   merge(1,0,model%bridge_supports('fit_predict')),merge(1,0,model%can_transform()), &
   merge(1,0,model%bridge_supports('predict')),merge(1,0,model%bridge_supports('predict_proba')), &
   merge(1,0,model%bridge_supports('score_samples')),merge(1,0,model%can_inverse()), &
   merge(1,0,model%bridge_supports('decision_function')),merge(1,0,model%bridge_supports('predict_log_proba'))
  if(allocated(training))then
   print *,training
  else
   print *
  end if
  if(storage==1)then
   labels=model%predict_class(sq);real_labels=model%predict(sq);train_query=model%predict_class(sx)
   mapped=model%transform_mixed(sq);distance=mapped%dense;value=model%score_weighted(sq,qw)
  else
   labels=model%predict_class(q);real_labels=model%predict(q);train_query=model%predict_class(x)
   distance=model%transform(q);value=model%score_weighted(q,qw)
  end if
  call require(all(real_labels==real(labels,dp)),'Pipeline typed cluster labels agree')
  print *,labels;print *,distance;print *,value;print *,train_query
  if(operation==2)then
   print *,extra
  else
   print *
  end if
  names=model%get_feature_names_out()
  do i=1,size(names)
   print '(a)',names(i)%text
  end do
  if(allocated(reference))deallocate(reference)
  if(allocated(training))deallocate(training)
  if(allocated(extra))deallocate(extra)
  deallocate(x,q,w,qw)
 end do
contains
 recursive subroutine build(chain,kind,mode,seed,x,storage,reference)
  type(pipeline),intent(out)::chain
  integer,intent(in)::kind,mode,seed,storage
  real(dp),intent(in)::x(:,:)
  class(*),allocatable,target,intent(inout)::reference
  class(*),allocatable::cluster,prefix
  type(pipeline)::inner
  type(standard_scaler)::s
  type(feature_union)::u
  type(column_transformer)::c
  type(nmf)::reduce
  type(frozen_estimator)::f
  type(composition_matrix)::input
  s%with_mean=.false.;call make_cluster(cluster,kind,seed)
  if(storage==0)then
   input%dense=x
  else
   input%sparse=csr_from_dense(x)
  end if
  if(mode==1.or.mode==7)then
   call build(inner,kind,0,seed,x,storage,reference)
   allocate(chain%steps(1));chain%steps(1)%name='inner'
   if(mode==1)then
    allocate(chain%steps(1)%model,source=inner)
   else
    allocate(reference,source=inner)
    select type(r=>reference)
    type is(pipeline)
     if(storage==0)then
      call r%fit(x)
     else
      call r%fit(input%sparse)
     end if
    end select
    call f%set_params(reference);allocate(chain%steps(1)%model,source=f)
   end if
   return
  end if
  if(mode==4.or.mode==6)then
   allocate(chain%steps(1));chain%steps(1)%name='cluster'
   if(mode==4)then
    allocate(chain%steps(1)%model,source=cluster)
   else
    allocate(reference,source=cluster);call fit_kmeans_storage(reference,input)
    call f%set_params(reference);allocate(chain%steps(1)%model,source=f)
   end if
   return
  end if
  allocate(chain%steps(2));chain%steps(1)%name='features';chain%steps(2)%name='cluster'
  select case(mode)
  case(0);allocate(chain%steps(1)%model,source=s)
  case(2)
   allocate(u%transformer_list(2));u%transformer_list(1)%name='distance';u%transformer_list(2)%name='raw'
   allocate(u%transformer_list(1)%model,source=cluster);u%transformer_list(2)%action='passthrough'
   allocate(chain%steps(1)%model,source=u)
  case(3)
   allocate(c%transformers(1));c%transformers(1)%name='distance';c%transformers(1)%columns=[1,2]
   allocate(c%transformers(1)%model,source=cluster);c%remainder%action='passthrough'
   allocate(chain%steps(1)%model,source=c)
  case(5)
   reduce%n_components=2;reduce%solver='cd';reduce%max_iter=1;reduce%tol=0;reduce%init='random';reduce%random_state=seed
   allocate(chain%steps(1)%model,source=reduce)
  end select
  allocate(chain%steps(2)%model,source=cluster)
 end subroutine
 subroutine make_cluster(model,kind,seed)
  class(*),allocatable,intent(out)::model
  integer,intent(in)::kind,seed
  select case(kind)
  case(0);allocate(model,source=kmeans(n_clusters=2,n_init=1,max_iter=4,random_state=seed))
  case(1);allocate(model,source=mini_batch_kmeans(n_clusters=2,n_init=1,max_iter=2,batch_size=8,init_size=7, &
   max_no_improvement=-1,reassignment_ratio=0._dp,random_state=seed))
  case(2);allocate(model,source=bisecting_kmeans(n_clusters=2,n_init=1,max_iter=4,random_state=seed))
  end select
 end subroutine
end program
