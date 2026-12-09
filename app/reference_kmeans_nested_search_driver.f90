program reference_kmeans_nested_search_driver
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:kmeans,mini_batch_kmeans,bisecting_kmeans
 use sklearn_kmeans_composition,only:fit_kmeans_storage
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:nmf
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_frozen,only:frozen_estimator
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_search,only:grid_search_cv,randomized_search_cv,halving_grid_search_cv,halving_random_search_cv,param
 implicit none
 class(grid_search_cv),allocatable::search
 type(pipeline)::model
 class(*),allocatable,target::reference
 real(dp)::x(48,3),q(5,3),w(48),qw(5),before,value
 real(dp),allocatable::distance(:,:)
 integer,allocatable::labels(:)
 integer::kind,family,mode,with_y,weighted,trained,seed,ios
 character(:),allocatable::path
 do
  read(*,*,iostat=ios)kind,family,mode,with_y,weighted,trained,seed
  if(ios<0)exit
  call require(ios==0,'invalid nested clustering search request')
  read(*,*)x;read(*,*)q;read(*,*)w;read(*,*)qw
  call build(model,kind,mode,seed,x,0,reference)
  if(trained==1)then
   call model%fit(x);before=model%score(q)
  end if
  select case(family)
  case(0);allocate(grid_search_cv::search)
  case(1);allocate(randomized_search_cv::search)
  case(2);allocate(halving_grid_search_cv::search)
  case(3);allocate(halving_random_search_cv::search)
  end select
  allocate(search%estimator,source=model)
  path='cluster__';if(mode==1)path='inner__cluster__'
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
  search%param_grid(1)%axes(1)%name=path//'max_iter';search%param_grid(1)%axes(1)%values=[param(2),param(4)]
  search%param_grid(1)%axes(2)%name=path//'n_init';search%param_grid(1)%axes(2)%values=[param(1),param(2)]
  search%cv=3;search%return_train_score=.true.
  select type(search)
  class is(randomized_search_cv);search%n_iter=3;search%random_state=seed
  class is(halving_grid_search_cv)
   search%min_resources=12;search%max_resources=48;search%factor=2;search%random_state=seed
   select type(search)
   type is(halving_random_search_cv);search%n_candidates=4
   end select
  end select
  if(weighted==0)then
   select case(with_y)
   case(0);call search%fit(x)
   case(1);call search%fit(x,spread(1._dp,1,48))
   case(2);call search%fit(x,spread(1,1,48))
   end select
  else
   select case(with_y)
   case(0);call search%fit(x,sample_weight=w)
   case(1);call search%fit(x,spread(1._dp,1,48),sample_weight=w)
   case(2);call search%fit(x,spread(1,1,48),sample_weight=w)
   end select
  end if
  value=search%score(q);distance=search%transform(q);labels=search%predict_class(q)
  if(trained==1)then
   select type(p=>search%estimator)
   type is(pipeline);call require(p%score(q)==before,'nested clustering search leaves prototype unchanged')
   end select
  end if
  print *,size(search%cv_results_%params),search%best_index_,search%best_score_,value
  print *,search%cv_results_%split_test_score;print *,search%cv_results_%split_train_score
  print *,search%cv_results_%mean_test_score;print *,search%cv_results_%std_test_score;print *,search%cv_results_%rank_test_score
  print *,labels;print *,distance
  select type(search)
  class is(halving_grid_search_cv);print *,search%n_iterations_;print *,search%n_resources_;print *,search%n_candidates_
  class default;print *,0;print *;print *
  end select
  deallocate(search)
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
