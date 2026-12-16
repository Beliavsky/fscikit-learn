program reference_mean_shift_constructor
 use sklearn_common,only:dp
 use sklearn_cluster,only:mean_shift
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_parameter_space,only:param
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 implicit none
 type(mean_shift)::model,empty
 type(pipeline)::pipe,empty_pipe
 type(standard_scaler)::scale
 class(grid_search_cv),allocatable::search
 real(dp),allocatable::x(:,:),q(:,:),seeds(:,:),centers(:,:)
 integer,allocatable::labels(:),train(:),query(:)
 integer::n,p,m,family,ns,sp,i,ios,bins,freq,all_points,iters,niter,features,ncenters
 real(dp)::bandwidth
 character(:),allocatable::prefix
 do
  read(*,*,iostat=ios)n,p,m,family,ns,sp,bandwidth,bins,freq,all_points,iters
  if(ios/=0)exit
  allocate(x(n,p),q(m,p));do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  if(ns>=0)then;allocate(seeds(ns,sp));do i=1,ns;read(*,*)seeds(i,:);end do;end if
  model=empty;model%bandwidth=bandwidth;model%bin_seeding=bins==1;model%min_bin_freq=freq
  model%cluster_all=all_points==1;model%max_iter=iters
  if(ns>=0)model%seeds=seeds
  pipe=empty_pipe;allocate(pipe%steps(2));pipe%steps(1)%name='scale';pipe%steps(2)%name='mean'
  scale%with_mean=.false.;allocate(pipe%steps(1)%model,source=scale);allocate(pipe%steps(2)%model,source=model)
  if(family>=2)then
   if(family==2)then;allocate(grid_search_cv::search);allocate(search%estimator,source=model);prefix=''
   else
    allocate(randomized_search_cv::search)
    select type(search);type is(randomized_search_cv);search%n_iter=3;search%random_state=42;end select
    allocate(search%estimator,source=pipe);prefix='mean__'
   end if
   search%cv=3;search%scorer_func=>score
   allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'bandwidth';search%param_grid(1)%axes(1)%values=[param(.75_dp),param()]
   search%param_grid(1)%axes(2)%name=prefix//'seeds';search%param_grid(1)%axes(2)%values=[param(),param(seeds)]
   call search%fit(x);train=search%predict_class(x);query=search%predict_class(q);labels=train
   select type(fitted=>search%best_estimator_)
   type is(mean_shift);centers=fitted%cluster_centers_;niter=fitted%n_iter_;features=fitted%n_features_in_
   type is(pipeline)
    select type(last=>fitted%steps(2)%model)
    type is(mean_shift);centers=last%cluster_centers_;niter=last%n_iter_;features=last%n_features_in_
    end select
   end select
  else if(family==0)then
   labels=model%fit_predict(x);train=model%predict(x);query=model%predict(q)
   centers=model%cluster_centers_;niter=model%n_iter_;features=model%n_features_in_
  else
   labels=pipe%fit_predict(x);train=pipe%predict_class(x);query=pipe%predict_class(q)
   select type(fitted=>pipe%steps(2)%model)
   type is(mean_shift);centers=fitted%cluster_centers_;niter=fitted%n_iter_;features=fitted%n_features_in_
   end select
  end if
  write(*,'(*(es26.17e3,1x))')transpose(centers)
  write(*,'(*(i0,1x))')labels
  write(*,'(*(i0,1x))')train
  write(*,'(*(i0,1x))')query
  write(*,'(*(i0,1x))')features,niter,size(centers,1)
  if(family>=2)then
   write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
   write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
   write(*,'(i0,1x,es26.17e3)')search%best_index_-1,search%best_score_
   deallocate(search)
  else
   write(*,*);write(*,*);write(*,*)
  end if
  deallocate(x,q);if(allocated(seeds))deallocate(seeds)
 end do
contains
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-100
  select type(model)
  type is(mean_shift);v=-real(size(model%cluster_centers_,1),dp)
  type is(pipeline)
   select type(last=>model%steps(2)%model)
   type is(mean_shift);v=-real(size(last%cluster_centers_,1),dp)
   end select
  end select
 end function
end program
