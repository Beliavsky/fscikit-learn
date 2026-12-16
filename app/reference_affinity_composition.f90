program reference_affinity_composition
 use sklearn_common,only:dp
 use sklearn_cluster,only:affinity_propagation
 use sklearn_pipeline,only:pipeline
 use sklearn_sparse,only:csr_from_dense
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 implicit none
 type(affinity_propagation)::model,empty
 type(pipeline)::pipe,inner,empty_pipe
 type(parameter_set)::settings
 class(grid_search_cv),allocatable::search
 real(dp),allocatable::x(:,:)
 real(dp)::prefs(2,2)
 integer,allocatable::labels(:),pred(:)
 integer::n,p,family,storage,aff,pref,control,i,ios
 character(:),allocatable::prefix
 allocate(settings%items(1));settings%items(1)%name='preference'
 do
  read(*,*,iostat=ios)n,p,family,storage,aff,pref,control
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  model=empty;model%random_state=42;model%damping=.7_dp;model%max_iter=60;model%convergence_iter=5
  if(control==1)then;model%max_iter=1;model%convergence_iter=15;end if
  if(aff==1)model%affinity='precomputed'
  select case(pref)
  case(0);settings%items(1)%value=param()
  case(1);settings%items(1)%value=param(-3._dp)
  case(2);settings%items(1)%value=param([-2._dp,-4._dp])
  case(3);prefs(1,:)=[-2._dp,-3._dp];prefs(2,:)=[-4._dp,-5._dp];settings%items(1)%value=param(prefs)
  end select
  call set_search_params(model,settings)
  pipe=empty_pipe;inner=empty_pipe
  allocate(pipe%steps(1));pipe%steps(1)%name='ap'
  if(family==2)then
   allocate(inner%steps(1));inner%steps(1)%name='ap';allocate(inner%steps(1)%model,source=model)
   allocate(pipe%steps(1)%model,source=inner)
  else
   allocate(pipe%steps(1)%model,source=model)
  end if
  if(family>=3)then
   if(family==3)then;allocate(grid_search_cv::search);allocate(search%estimator,source=model);prefix=''
   else
    allocate(randomized_search_cv::search)
    select type(search);type is(randomized_search_cv);search%n_iter=3;search%random_state=31;end select
    allocate(search%estimator,source=pipe);prefix='ap__'
   end if
   search%cv=3;search%scorer_func=>score
   allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'damping';search%param_grid(1)%axes(1)%values=[param(.6_dp),param(.8_dp)]
   search%param_grid(1)%axes(2)%name=prefix//'preference';search%param_grid(1)%axes(2)%values=[param(),param(-3._dp)]
   call search%fit(x)
   if(aff==0)then;pred=search%predict_class(x);else;allocate(pred(0));end if
   call report(search%best_estimator_,pred)
   write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
   write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
   write(*,'(i0,1x,es26.17e3)')search%best_index_-1,search%best_score_
   deallocate(search)
  else
   if(family==0)then
    if(storage==0)then;labels=model%fit_predict(x);else;labels=model%fit_predict(csr_from_dense(x));end if
    if(aff==0)then;pred=model%predict(x);else;allocate(pred(0));end if
    call report(model,pred)
   else
    if(storage==0)then;labels=pipe%fit_predict(x);else;labels=pipe%fit_predict(csr_from_dense(x));end if
    if(aff==0)then
     if(storage==0)then;pred=pipe%predict_class(x);else;pred=pipe%predict_class(csr_from_dense(x));end if
    else;allocate(pred(0));end if
    call report(pipe,pred)
   end if
   write(*,*);write(*,*);write(*,*)
  end if
  deallocate(x,pred)
 end do
contains
 recursive subroutine report(m,pred)
  class(*),intent(in)::m
  integer,intent(in)::pred(:)
  select type(m)
  type is(affinity_propagation)
   write(*,'(*(i0,1x))')m%cluster_centers_indices_
   write(*,'(*(i0,1x))')m%labels_
   write(*,'(*(i0,1x))')pred
   write(*,'(*(i0,1x))')m%n_features_in_,m%n_iter_,size(m%cluster_centers_indices_)
   write(*,'(*(es26.17e3,1x))')m%affinity_matrix_
  type is(pipeline);call report(m%steps(size(m%steps))%model,pred)
  end select
 end subroutine
 recursive real(dp)function count_centers(m)result(v)
  class(*),intent(in)::m
  v=-100
  select type(m)
  type is(affinity_propagation);v=-real(size(m%cluster_centers_indices_),dp)
  type is(pipeline);v=count_centers(m%steps(size(m%steps))%model)
  end select
 end function
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=count_centers(model)
 end function
end program
