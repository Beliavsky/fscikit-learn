program reference_lle_neighbors
 use sklearn_common,only:dp
 use sklearn_locally_linear,only:locally_linear_embedding
 use sklearn_pipeline,only:pipeline
 use sklearn_parameter_space,only:param
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 implicit none
 type(locally_linear_embedding)::model,empty
 type(pipeline)::pipe,inner,empty_pipe
 class(grid_search_cv),allocatable::search
 real(dp),allocatable::x(:,:),q(:,:),z(:,:)
 integer::n,p,m,family,algorithm,method,control,i,ios
 character(:),allocatable::prefix
 do
  read(*,*,iostat=ios)n,p,m,family,algorithm,method,control
  if(ios/=0)exit
  allocate(x(n,p),q(m,p));do i=1,n;read(*,*)x(i,:);end do;do i=1,m;read(*,*)q(i,:);end do
  model=empty;model%n_neighbors=8;model%eigen_solver='dense';model%random_state=42
  select case(algorithm)
  case(0);model%neighbors_algorithm='auto'
  case(1);model%neighbors_algorithm='brute'
  case(2);model%neighbors_algorithm='kd_tree'
  case(3);model%neighbors_algorithm='ball_tree'
  end select
  select case(method)
  case(0);model%method='standard'
  case(1);model%method='hessian'
  case(2);model%method='modified'
  case(3);model%method='ltsa'
  end select
  if(control==3)model%n_components=1
  pipe=empty_pipe;inner=empty_pipe;allocate(pipe%steps(1));pipe%steps(1)%name='map'
  if(family==2)then
   allocate(inner%steps(1));inner%steps(1)%name='map';allocate(inner%steps(1)%model,source=model)
   allocate(pipe%steps(1)%model,source=inner)
  else;allocate(pipe%steps(1)%model,source=model);end if
  if(family>=3)then
   if(family==3)then;allocate(grid_search_cv::search);allocate(search%estimator,source=model);prefix=''
   else
    allocate(randomized_search_cv::search)
    select type(search);type is(randomized_search_cv);search%n_iter=3;search%random_state=31;end select
    allocate(search%estimator,source=pipe);prefix='map__'
   end if
   search%cv=3;search%scorer_func=>score;allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'neighbors_algorithm'
   search%param_grid(1)%axes(1)%values=[param('brute'),param('kd_tree'),param('ball_tree')]
   search%param_grid(1)%axes(2)%name=prefix//'n_neighbors';search%param_grid(1)%axes(2)%values=[param(7),param(8)]
   call search%fit(x);z=search%transform(q);call report(search%best_estimator_,z)
   write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
   write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
   write(*,'(i0,1x,es26.17e3)')search%best_index_-1,search%best_score_;deallocate(search)
  else
   if(family==0)then
    call model%fit(x)
    if(control==1)model%n_neighbors=4
    if(control==2)model%neighbors_algorithm='bad'
    if(control==3)model%n_components=3
    z=model%transform(q);call report(model,z)
   else
    call pipe%fit(x);z=pipe%transform(q);call report(pipe,z)
   end if
   write(*,*);write(*,*);write(*,*)
  end if
  deallocate(x,q)
 end do
contains
 recursive subroutine report(m,z)
  class(*),intent(in)::m
  real(dp),intent(in)::z(:,:)
  integer::backend
  select type(m)
  type is(locally_linear_embedding)
   backend=1
   if(m%neighbors_method_=='kd_tree')backend=2
   if(m%neighbors_method_=='ball_tree')backend=3
   write(*,'(*(i0,1x))')m%n_features_in_,m%n_features_out_,backend,size(z,2)
   write(*,'(*(i0,1x))')m%neighbors_
   write(*,'(*(es26.17e3,1x))')m%weights_
   write(*,'(*(es26.17e3,1x))')m%embedding_
   write(*,'(*(es26.17e3,1x))')z
   write(*,'(es26.17e3)')m%reconstruction_error_
  type is(pipeline);call report(m%steps(size(m%steps))%model,z)
  end select
 end subroutine
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-1
 end function
end program
