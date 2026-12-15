! sklearn 1.6.1 neighbors/_base.py query dispatch and exclusion rules (BSD).
! Scalar kernels/selection retain their existing upstream notices.
! Owned Fortran results and dense block adapters are native MIT contributions.
module sklearn_neighbor_query
 use sklearn_common,only:dp,require,check_x
 use sklearn_distance_metrics,only:distance_metric
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_pairwise_distances,only:scipy_mahalanobis,pairwise_self_parameters
 use sklearn_neighbor_tree,only:neighbor_kd_tree
 use sklearn_neighbor_ball_tree,only:neighbor_ball_tree
 use sklearn_neighbor_selection,only:argkmin_order,pairwise_knn_order,neighbor_simultaneous_sort
 use sklearn_neighbor_gram,only:neighbor_row_norm,neighbor_middle_term
 use sklearn_pairwise_reductions,only:metric_kind,row_distance,extended_distance
 use sklearn_pairwise_chunks,only:pairwise_distances_chunked,pairwise_distance_iterator,distance_chunk
 use sklearn_sparse,only:csr_matrix
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 private
 public::neighbor_query_state,check_neighbor_x
 type::neighbor_query_state
  private
  character(16)::metric='minkowski',method='brute'
  real(dp)::power=2
  integer::n=0,p=0,kind=0
  type(distance_metric),allocatable::object_
  type(neighbor_metric_parameters)::params_
  logical::parameterized_=.false.,classmode_=.false.
  type(neighbor_kd_tree)::kd
  type(neighbor_ball_tree)::ball
 contains
  procedure::fit=>state_fit
  procedure::fit_csr=>state_fit_csr
  procedure::kneighbors_from_csr=>state_knn_from_csr
  procedure::radius_from_csr=>state_radius_from_csr
  procedure::kneighbors=>state_knn
  procedure::radius_graph=>state_radius
  procedure::kneighbors_csr=>state_knn_csr
  procedure::radius_graph_csr=>state_radius_csr
  procedure::fit_method=>state_method
  procedure::uses_metric_parameters=>state_parameters
  procedure::effective_power=>state_power
  procedure::classmode_kernel=>state_classmode
 end type
contains
 function state_method(self)result(method)
  class(neighbor_query_state),intent(in)::self
  character(16)::method
  method=self%method
 end function
 logical function state_parameters(self)result(value)
  class(neighbor_query_state),intent(in)::self
  value=self%parameterized_
 end function
 real(dp)function state_power(self)result(value)
  class(neighbor_query_state),intent(in)::self
  value=self%power
 end function
 subroutine state_classmode(self)
  class(neighbor_query_state),intent(inout)::self
  self%classmode_=.true.
 end subroutine
 subroutine check_neighbor_x(x,metric,n_samples)
  real(dp),intent(in)::x(:,:)
  character(*),intent(in)::metric
  integer,optional,intent(in)::n_samples
  if(metric=='nan_euclidean')then
   call require(size(x,1)>0.and.size(x,2)>0,'X must be nonempty')
   call require(all(ieee_is_finite(x).or.ieee_is_nan(x)),'X contains infinity')
  else
   call check_x(x)
  end if
  if(present(n_samples))call require(size(x,1)==n_samples,'X and y sample counts differ')
 end subroutine
 subroutine state_fit(self,training,metric,p,algorithm,leaf_size,n_neighbors,metric_object,metric_params,radius_only)
  class(neighbor_query_state),intent(inout)::self
  real(dp),intent(in)::training(:,:),p
  character(*),intent(in)::metric,algorithm
  integer,intent(in)::leaf_size,n_neighbors
  type(distance_metric),optional,intent(in)::metric_object
  type(neighbor_metric_parameters),optional,intent(in)::metric_params
  type(neighbor_metric_parameters)::constructor_params,empty_params
  type(distance_metric)::configured
  logical,optional,intent(in)::radius_only
  logical::kd_ok,ball_ok,auto_tree
  character(16)::tree_metric
  type(neighbor_kd_tree)::empty_kd
  type(neighbor_ball_tree)::empty_ball
  if(present(metric_object))then
   call check_x(training)
  else
   call check_neighbor_x(training,metric)
  end if
  call require(n_neighbors>0,'n_neighbors must be positive')
  call require(leaf_size>0,'neighbor leaf_size must be positive')
  call require(.not.ieee_is_nan(p),'neighbor p is NaN')
  call require(p>0,'neighbor p must be positive')
  call require(any(algorithm==[character(16)::'auto','brute','kd_tree','ball_tree']),'unknown neighbor algorithm')
  if(algorithm=='brute'.and..not.present(metric_object)) &
   call require(metric/='p'.and.metric/='infinity','metric is not valid for brute neighbors')
  self%n=size(training,1);self%p=size(training,2);self%metric=metric;self%power=p
  self%params_=empty_params;self%parameterized_=.false.;self%classmode_=.false.
  if(allocated(self%object_))deallocate(self%object_)
  if(present(metric_object))then
   call require(metric_object%type_name()/='Uninitialized','neighbor metric object is uninitialized')
   allocate(self%object_,source=metric_object%parameter_copy())
   self%metric='__object__';self%kind=0;self%method=algorithm
   if(algorithm=='auto')self%method='brute'
   self%kd=empty_kd;self%ball=empty_ball
   if(self%method=='kd_tree')call self%kd%fit(training,leaf_size=leaf_size,metric_object=metric_object)
   if(self%method=='ball_tree')call self%ball%fit(training,leaf_size=leaf_size,metric_object=metric_object)
   return
  end if
  if(present(metric_params))constructor_params=metric_params
  call constructor_params%resolve(metric,p,self%metric,self%power,self%params_)
  self%parameterized_=constructor_params%configured().and.self%params_%configured()
  if(any(metric==[character(16)::'seuclidean','mahalanobis']))self%parameterized_=.true.
  self%kind=0
  if(self%metric/='precomputed')self%kind=metric_kind(self%metric)
  if(metric=='p')self%kind=3
  call require(any(self%kind==[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,22,23]).or. &
   self%metric=='precomputed','unsupported neighbor query metric')
  if(self%metric=='precomputed')then
   call require(self%n==self%p,'precomputed neighbor fit must be square')
   call require(all(training>=0),'precomputed neighbor distances must be nonnegative')
  end if
  kd_ok=any(self%metric==[character(16)::'euclidean','l2','manhattan','cityblock','l1', &
   'chebyshev','infinity','minkowski','p'])
  ball_ok=kd_ok.or.any(self%metric==[character(16)::'haversine','braycurtis','canberra','hamming', &
   'dice','jaccard','rogerstanimoto','russellrao','sokalmichener','sokalsneath','seuclidean','mahalanobis'])
  self%method=algorithm
  auto_tree=n_neighbors<self%n/2
  if(present(radius_only))then
   if(radius_only)auto_tree=.true.
  end if
  if(algorithm=='auto')then
   self%method='brute'
   if(self%metric/='precomputed'.and.self%p<=15.and.auto_tree)then
    if(kd_ok)self%method='kd_tree'
    if(.not.kd_ok.and.ball_ok)self%method='ball_tree'
    if(self%metric=='minkowski'.and.allocated(self%params_%w))self%method='ball_tree'
   end if
   if(self%metric=='minkowski'.and..not.ieee_is_nan(self%power))then
    if(self%power<1)self%method='brute'
   end if
  end if
  if(self%method=='kd_tree'.and.self%metric=='minkowski')call require(.not.allocated(self%params_%w), &
   'weighted named Minkowski requires brute or BallTree')
  if(self%method=='kd_tree')call require(kd_ok,'metric is not supported by KDTree')
  if(self%method=='ball_tree')call require(ball_ok,'metric is not supported by BallTree')
  if(self%method/='brute'.and.self%metric=='minkowski'.and..not.ieee_is_nan(self%power)) &
   call require(self%power>=1,'tree neighbors require Minkowski p at least one')
  tree_metric=self%metric;if(tree_metric=='p')tree_metric='minkowski'
  self%kd=empty_kd;self%ball=empty_ball
  if(self%method=='brute'.and.self%metric=='euclidean')self%parameterized_=.false.
  if(self%method/='brute'.and.self%parameterized_)then
   configured=self%params_%kernel(self%metric,self%power)
   allocate(self%object_,source=configured%parameter_copy())
   if(self%method=='kd_tree')call self%kd%fit(training,leaf_size=leaf_size,metric_object=configured)
   if(self%method=='ball_tree')call self%ball%fit(training,leaf_size=leaf_size,metric_object=configured)
  else
   if(self%method=='kd_tree')call self%kd%fit(training,tree_metric,self%power,leaf_size)
   if(self%method=='ball_tree')call self%ball%fit(training,tree_metric,self%power,leaf_size)
  end if
 end subroutine
 subroutine state_fit_csr(self,training,metric_object)
  class(neighbor_query_state),intent(inout)::self
  type(csr_matrix),intent(in)::training
  type(distance_metric),intent(in)::metric_object
  type(neighbor_kd_tree)::empty_kd
  type(neighbor_ball_tree)::empty_ball
  call training%validate()
  call require(training%n_rows>0.and.training%n_cols>0,'neighbor sparse X must be nonempty')
  call require(all(ieee_is_finite(training%data)),'neighbor sparse X contains NaN or infinity')
  call require(metric_object%type_name()/='Uninitialized','neighbor metric object is uninitialized')
  self%n=training%n_rows;self%p=training%n_cols;self%metric='__object__';self%kind=0;self%method='brute'
  self%parameterized_=.false.;self%classmode_=.false.
  self%kd=empty_kd;self%ball=empty_ball
  if(allocated(self%object_))deallocate(self%object_)
  allocate(self%object_,source=metric_object%parameter_copy())
 end subroutine
 subroutine state_knn_from_csr(self,training,x,distances,indices,n_neighbors,x_csr,metric_state)
  class(neighbor_query_state),intent(in)::self
  type(csr_matrix),target,intent(in)::training
  real(dp),target,optional,intent(in)::x(:,:)
  type(csr_matrix),target,optional,intent(in)::x_csr
  real(dp),allocatable,intent(out)::distances(:,:)
  integer,allocatable,intent(out)::indices(:,:)
  integer,intent(in)::n_neighbors
  type(distance_metric),optional,intent(inout)::metric_state
  type(csr_matrix)::unused
  call query_rows(self,x=x,k=n_neighbors,radius=0._dp,by_radius=.false.,distances=distances, &
   indices=indices,graph=unused,x_csr=x_csr,training_csr=training,metric_state=metric_state)
 end subroutine
 function state_radius_from_csr(self,training,x,radius,x_csr,sort_results)result(graph)
  class(neighbor_query_state),intent(in)::self
  type(csr_matrix),target,intent(in)::training
  real(dp),target,optional,intent(in)::x(:,:)
  type(csr_matrix),target,optional,intent(in)::x_csr
  real(dp),intent(in)::radius
  logical,optional,intent(in)::sort_results
  type(csr_matrix)::graph
  real(dp),allocatable::unused_d(:,:)
  integer,allocatable::unused_i(:,:)
  call query_rows(self,x=x,k=0,radius=radius,by_radius=.true.,distances=unused_d, &
   indices=unused_i,graph=graph,x_csr=x_csr,training_csr=training,sort_results=sort_results)
 end function
 subroutine state_knn(self,training,x,distances,indices,n_neighbors,exclude_self,allow_nan,metric_state)
  class(neighbor_query_state),intent(in)::self
  real(dp),target,intent(in)::training(:,:)
  real(dp),target,optional,intent(in)::x(:,:)
  real(dp),allocatable,intent(out)::distances(:,:)
  integer,allocatable,intent(out)::indices(:,:)
  integer,intent(in)::n_neighbors
  logical,optional,intent(in)::exclude_self,allow_nan
  type(distance_metric),optional,intent(inout)::metric_state
  type(csr_matrix)::unused
  call query_rows(self,training,x,n_neighbors,0._dp,.false.,exclude_self,distances,indices,unused,allow_nan=allow_nan,metric_state=metric_state)
 end subroutine
 function state_radius(self,training,x,radius,exclude_self,sort_results,allow_nan)result(graph)
  class(neighbor_query_state),intent(in)::self
  real(dp),target,intent(in)::training(:,:)
  real(dp),target,optional,intent(in)::x(:,:)
  real(dp),intent(in)::radius
  logical,optional,intent(in)::exclude_self
  logical,optional,intent(in)::sort_results,allow_nan
  type(csr_matrix)::graph
  real(dp),allocatable::unused_d(:,:)
  integer,allocatable::unused_i(:,:)
  call query_rows(self,training,x,0,radius,.true.,exclude_self,unused_d,unused_i,graph,sort_results,allow_nan)
 end function
 subroutine state_knn_csr(self,training,x,distances,indices,n_neighbors,metric_state)
  class(neighbor_query_state),intent(in)::self
  real(dp),target,intent(in)::training(:,:)
  type(csr_matrix),target,intent(in)::x
  real(dp),allocatable,intent(out)::distances(:,:)
  integer,allocatable,intent(out)::indices(:,:)
  integer,intent(in)::n_neighbors
  type(distance_metric),optional,intent(inout)::metric_state
  type(csr_matrix)::unused
  call query_rows(self,training,k=n_neighbors,radius=0._dp,by_radius=.false.,distances=distances, &
   indices=indices,graph=unused,x_csr=x,metric_state=metric_state)
 end subroutine
 function state_radius_csr(self,training,x,radius,sort_results)result(graph)
  class(neighbor_query_state),intent(in)::self
  real(dp),target,intent(in)::training(:,:)
  type(csr_matrix),target,intent(in)::x
  real(dp),intent(in)::radius
  logical,optional,intent(in)::sort_results
  type(csr_matrix)::graph
  real(dp),allocatable::unused_d(:,:)
  integer,allocatable::unused_i(:,:)
  call query_rows(self,training,k=0,radius=radius,by_radius=.true.,distances=unused_d, &
   indices=unused_i,graph=graph,sort_results=sort_results,x_csr=x)
 end function
 function stable_order(values)result(order)
  real(dp),intent(in)::values(:)
  integer,allocatable::order(:),work(:)
  integer::n,width,first,middle,last,left,right,out,i
  logical::take_left
  n=size(values);order=[(i,i=1,n)];allocate(work(n));width=1
  do while(width<n)
   first=1
   do while(first<=n)
    middle=first+min(width,n-first+1);last=middle+min(width,n-middle+1)-1
    left=first;right=middle
    do out=first,last
     if(left>=middle)then
      take_left=.false.
     else if(right>last)then
      take_left=.true.
     else if(ieee_is_nan(values(order(left))))then
      take_left=ieee_is_nan(values(order(right)))
     else if(ieee_is_nan(values(order(right))))then
      take_left=.true.
     else
      take_left=values(order(left))<=values(order(right))
     end if
     if(take_left)then
      work(out)=order(left);left=left+1
     else
      work(out)=order(right);right=right+1
     end if
    end do
    first=last+1
   end do
   order=work
   if(width>=n-width)exit
   width=2*width
  end do
 end function
 logical function fallback(self)result(value)
  class(neighbor_query_state),intent(in)::self
  value=any(self%kind==[7,8,12,13,14,15,16,17,18,19,20]).or. &
   (self%parameterized_.and.self%kind==23)
 end function
 real(dp)function actual(self,key)result(value)
  class(neighbor_query_state),intent(in)::self
  real(dp),intent(in)::key
  if(allocated(self%object_))then
   value=self%object_%rdist_to_dist(key);return
  end if
  value=key
  if(any(self%kind==[1,3,22]))value=sqrt(key)
  if(self%kind==6)value=key**(1._dp/self%power)
  if(self%kind==9)value=2*asin(sqrt(key))
 end function
 subroutine query_rows(self,training,x,k,radius,by_radius,exclude_self,distances,indices,graph,sort_results,allow_nan,x_csr,training_csr,metric_state)
  class(neighbor_query_state),intent(in)::self
  real(dp),target,optional,intent(in)::training(:,:)
  real(dp),target,optional,intent(in)::x(:,:)
  type(csr_matrix),target,optional,intent(in)::x_csr,training_csr
  integer,intent(in)::k
  real(dp),intent(in)::radius
  logical,intent(in)::by_radius
  logical,optional,intent(in)::exclude_self
  real(dp),allocatable,intent(out)::distances(:,:)
  integer,allocatable,intent(out)::indices(:,:)
  type(csr_matrix),intent(out)::graph
  logical,optional,intent(in)::sort_results,allow_nan
  type(distance_metric),optional,intent(inout)::metric_state
  type(distance_metric)::object_working
  type(pairwise_distance_iterator)::state
  type(distance_chunk)::chunk
  real(dp),allocatable::block(:,:),u(:),v(:),precision(:,:),unused_variance(:),tnorm(:),qnorm(:),values(:),grown_values(:),drow(:),selected(:)
  integer,allocatable::columns(:),grown_columns(:),ids(:),order(:)
  real(dp)::cutoff,key,middle
  integer(int64)::buffer_offset
  integer::kernel_row,kernel_column,buffer_row,buffer_column
  integer::m,take,row,i,j,first,span,nrows,offset_q,offset_t,chunk_q,chunk_t,used,capacity,q,remove,out,next
  logical::skip,available,heap,sorted,modes(size(ieee_all)),flags(size(ieee_all))
  logical,allocatable::undefined(:,:)
  call require(self%n>0,'neighbor query state is not fitted')
  if(present(training))then
   call require(size(training,1)==self%n.and.size(training,2)==self%p,'fitted neighbor storage shape changed')
  else
   call require(present(training_csr),'fitted neighbor storage is absent')
   call require(training_csr%n_rows==self%n.and.training_csr%n_cols==self%p,'fitted sparse neighbor storage shape changed')
   call require(allocated(self%object_).and.self%method=='brute','sparse state requires fitted brute metric object')
   call require(size(training_csr%data)>0,'metric object sparse training requires stored data')
  end if
  sorted=.false.;if(present(sort_results))sorted=sort_results
  m=self%n;skip=.not.present(x).and..not.present(x_csr)
  if(present(x))then
   if(present(allow_nan))then
    if(allow_nan)then
     call check_neighbor_x(x,'nan_euclidean')
    else
     call check_x(x)
    end if
   else
    call check_neighbor_x(x,self%metric)
   end if
   call require(size(x,2)==self%p,'neighbor query feature count mismatch');m=size(x,1)
   if(self%metric=='precomputed')call require(all(x>=0),'precomputed neighbor distances must be nonnegative')
  end if
  if(present(x_csr))then
   call require(allocated(self%object_).or.self%parameterized_,'CSR state adapter requires a fitted metric object')
   call require(.not.(self%parameterized_.and.self%metric=='mahalanobis'),'named Mahalanobis does not support sparse queries')
   call require(self%method=='brute','tree neighbor queries require dense input')
   call x_csr%validate()
   call require(x_csr%n_rows>0.and.x_csr%n_cols==self%p,'neighbor query feature count mismatch')
   call require(all(ieee_is_finite(x_csr%data)),'neighbor query contains NaN or infinity')
   call require(size(x_csr%data)>0,'metric object sparse query requires stored data')
   m=x_csr%n_rows
  end if
  if(present(exclude_self))skip=exclude_self
  if(skip)call require(.not.present(x),'self exclusion requires an omitted query array')
  if(self%kind==9)call require(self%p==2,'haversine requires two features')
  if(by_radius.and.self%method=='brute')call require(.not.allocated(self%object_).or.self%classmode_, &
   'brute radius queries require a named metric')
  if(by_radius.and.self%method=='brute'.and..not.fallback(self).and.self%metric/='precomputed')then
   if(.not.ieee_is_nan(radius))call require(radius>=0,'brute neighbor radius must be nonnegative')
  end if
  take=k
  if(.not.by_radius)then
   call require(k>0.and.k<=self%n,'n_neighbors exceeds training size')
   if(skip)call require(k<self%n,'self query requires fewer neighbors than training samples')
   if(skip)take=k+1
   allocate(distances(m,k),indices(m,k))
  end if
  graph%n_rows=m;graph%n_cols=self%n;used=0
  if(by_radius)then
   capacity=int(min(1024_int64,int(m,int64)*self%n))
   allocate(columns(capacity),values(capacity),graph%indptr(m+1));graph%indptr(1)=1
  end if
  call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
  call ieee_set_halting_mode(ieee_all,.false.)
  cutoff=radius
  if(any(self%kind==[1,3,22]))cutoff=radius*radius
  if(self%kind==6)cutoff=radius**self%power
  if(self%kind==9)cutoff=sin(.5_dp*radius)**2
  if(allocated(self%object_))cutoff=self%object_%dist_to_rdist(radius)
  heap=.not.fallback(self).and.self%metric/='precomputed'
  allocate(u(self%p),v(self%p))
  if(self%method/='brute')then
   do row=1,m
    call point(row,u)
    if(self%method=='kd_tree')then
     if(by_radius)then
      call self%kd%query_radius(u,radius,drow,ids)
     else
      call self%kd%query(u,take,drow,ids)
     end if
    else
     if(by_radius)then
      call self%ball%query_radius(u,radius,drow,ids)
     else
      call self%ball%query(u,take,drow,ids)
     end if
    end if
    call consume(drow,ids,.true.)
   end do
  else if(self%parameterized_.and.self%metric=='mahalanobis')then
   call require(.not.present(x_csr).and..not.present(training_csr),'named Mahalanobis requires dense input')
   call require(.not.allocated(self%params_%covariance).and..not.allocated(self%params_%v).and. &
    .not.allocated(self%params_%p).and..not.allocated(self%params_%w),'unsupported SciPy Mahalanobis parameter')
   if(allocated(self%params_%vi))then
    ! SciPy's dense wrapper consumes the first p*p C-order values even
    ! when a larger rank-two VI buffer was supplied. Keep all reads bounded.
    call require(size(self%params_%vi,kind=int64)>=int(self%p,int64)*self%p,'VI buffer is shorter than the feature square')
    allocate(precision(self%p,self%p))
    do kernel_row=1,self%p
     do kernel_column=1,self%p
      buffer_offset=(int(kernel_row,int64)-1)*self%p+kernel_column-1
      buffer_row=buffer_offset/size(self%params_%vi,2)+1
      buffer_column=int(mod(buffer_offset,int(size(self%params_%vi,2),int64)))+1
      precision(kernel_row,kernel_column)=self%params_%vi(buffer_row,buffer_column)
     end do
    end do
   else
    call require(.not.present(x),'Mahalanobis requires VI for distinct query inputs')
    call pairwise_self_parameters(training,'mahalanobis',unused_variance,precision)
   end if
   span=max(1,min(m,1048576/self%n))
   do first=0,m-1,span
    nrows=min(span,m-first)
    if(allocated(block))deallocate(block)
    allocate(block(nrows,self%n))
    do j=1,self%n
     v=training(j,:)
     do i=1,nrows
      row=first+i;call point(row,u)
      block(i,j)=scipy_mahalanobis(u,v,precision)
     end do
    end do
    do i=1,nrows
     row=first+i;call consume(block(i,:),[(j,j=1,self%n)],.false.)
    end do
   end do
  else if(allocated(self%object_).or.self%parameterized_)then
   if(allocated(self%object_))then
    object_working=self%object_%parameter_copy()
    if(present(metric_state))object_working=metric_state
   else
    object_working=self%params_%kernel(self%metric,self%power)
   end if
   span=max(1,min(m,1048576/self%n))
   do first=0,m-1,span
    nrows=min(span,m-first)
    ! Keep the original feature allocation visible to sparse kernels.
    ! Row-range evaluation bounds distance storage without cutting away the
    ! next row read by Source's Bray-Curtis exhausted-cursor behavior.
    if(present(x_csr))then
     if(present(training_csr))then
      block=object_working%pairwise(x_csr,training_csr,reduced=.true.,rows=[first+1,first+nrows])
     else
      block=object_working%pairwise(x_csr,training,reduced=.true.,rows=[first+1,first+nrows])
     end if
    else if(present(x))then
     if(present(training_csr))then
      block=object_working%pairwise(x,training_csr,reduced=.true.,rows=[first+1,first+nrows])
     else
      block=object_working%pairwise(x,training,reduced=.true.,symmetric=.false.,rows=[first+1,first+nrows])
     end if
    else if(present(training_csr))then
     block=object_working%pairwise(training_csr,training_csr,reduced=.true.,rows=[first+1,first+nrows])
    else
     block=object_working%pairwise(training,training,reduced=.true.,symmetric=.false.,rows=[first+1,first+nrows])
    end if
    undefined=object_working%undefined_pairs()
    do i=1,nrows
     row=first+i
     do j=1,self%n
      if(.not.undefined(i,j))cycle
      ! Source Bray-Curtis dereferences an exhausted cursor beyond its
      ! allocation here. Keep defined in-buffer behavior above and use the
      ! mathematical distance only for these nonportable pairs.
      if(present(x_csr))then
       call sparse_point(x_csr,row,u)
      else if(present(x))then
       u=x(row,:)
      else
       call sparse_point(training_csr,row,u)
      end if
      if(present(training_csr))then
       call sparse_point(training_csr,j,v)
      else
       v=training(j,:)
      end if
      middle=sum(abs(u)+abs(v));block(i,j)=0
      if(middle>0)block(i,j)=sum(abs(u-v))/middle
     end do
     call consume(block(i,:),[(j,j=1,self%n)],.false.)
    end do
   end do
  else if(fallback(self))then
   if(present(x))then
    state=pairwise_distances_chunked(x,training,metric=self%metric,working_memory=8._dp)
   else
    state=pairwise_distances_chunked(training,metric=self%metric,working_memory=8._dp)
   end if
   if(self%kind==7)call state%set_reference_memory(1024._dp)
   do
    available=state%next(chunk);if(.not.available)exit
    do i=1,size(chunk%distance%values,1)
     row=chunk%distance%start+i;call consume(chunk%distance%values(i,:),[(j,j=1,self%n)],.false.)
    end do
   end do
  else
   allocate(tnorm(self%n),qnorm(m));tnorm=0;qnorm=0
   if(any(self%kind==[1,2]))then
    do j=1,self%n;tnorm(j)=neighbor_row_norm(training(j,:));end do
    do i=1,m;call point(i,u);qnorm(i)=neighbor_row_norm(u);end do
   end if
   span=max(1,min(m,1048576/self%n))
   do first=0,m-1,span
    nrows=min(span,m-first);if(allocated(block))deallocate(block)
    allocate(block(nrows,self%n))
    do j=1,self%n
     v=training(j,:)
     do i=1,nrows
      row=first+i;call point(row,u)
      if(self%metric=='precomputed')then
       block(i,j)=u(j)
      else if(any(self%kind==[1,2]))then
       offset_q=mod(row-1,256)+1;offset_t=mod(j-1,256)+1
       chunk_q=min(256,m-(row-offset_q));chunk_t=min(256,self%n-(j-offset_t))
       middle=neighbor_middle_term(u,v,chunk_q,chunk_t,offset_q,offset_t)
       key=(qnorm(row)+middle)+tnorm(j)
       if(ieee_is_nan(key))key=0
       block(i,j)=max(0._dp,key)
      else if(self%kind<=9)then
       block(i,j)=row_distance(u,v,self%kind,self%power,.false.,.false.,.false.)
      else
       block(i,j)=extended_distance(u,v,self%kind,.false.,.false.,u/=0,v/=0)
      end if
     end do
    end do
    do i=1,nrows
     row=first+i;call consume(block(i,:),[(j,j=1,self%n)],.false.)
    end do
   end do
  end if
  if(by_radius)then
   graph%indices=columns(:used);graph%data=values(:used)
  end if
  if(present(metric_state).and.allocated(self%object_).and.self%method=='brute')metric_state=object_working
  call ieee_set_flag(ieee_all,flags);call ieee_set_halting_mode(ieee_all,modes)
 contains
  subroutine sparse_point(matrix,at,vector)
   type(csr_matrix),intent(in)::matrix
   integer,intent(in)::at
   real(dp),intent(out)::vector(:)
   integer::entry
   vector=0
   do entry=matrix%indptr(at),matrix%indptr(at+1)-1
    vector(matrix%indices(entry))=matrix%data(entry)
   end do
  end subroutine
  subroutine point(at,vector)
   integer,intent(in)::at
   real(dp),intent(out)::vector(:)
   if(present(x))then
    vector=x(at,:)
   else
    vector=training(at,:)
   end if
  end subroutine
  subroutine append(id,value)
   integer,intent(in)::id
   real(dp),intent(in)::value
   if(used==capacity)then
    call require(capacity<huge(1)-1,'neighbor graph exceeds integer capacity')
    next=int(min(int(huge(1)-1,int64),max(16_int64,2_int64*capacity+1)))
    allocate(grown_columns(next),grown_values(next))
    grown_columns(:used)=columns(:used);grown_values(:used)=values(:used)
    call move_alloc(grown_columns,columns);call move_alloc(grown_values,values);capacity=next
   end if
   used=used+1;columns(used)=id;values(used)=value
  end subroutine
  subroutine consume(d,cols,preselected)
   real(dp),intent(in)::d(:)
   integer,intent(in)::cols(:)
   logical,intent(in)::preselected
   real(dp)::value
   real(dp),allocatable::radius_values(:)
   integer,allocatable::radius_ids(:),radius_order(:)
   if(by_radius)then
    if(preselected)then
     radius_values=d;radius_ids=cols
    else
     radius_values=pack(d,d<=cutoff);radius_ids=pack(cols,d<=cutoff)
    end if
    if(sorted)then
     if(preselected.or.heap)then
      call neighbor_simultaneous_sort(radius_values,radius_ids)
     else
      radius_order=stable_order(radius_values)
      radius_values=radius_values(radius_order);radius_ids=radius_ids(radius_order)
     end if
    end if
    do q=1,size(radius_values)
     if(skip.and.radius_ids(q)==row)cycle
     value=radius_values(q);if(.not.preselected)value=actual(self,value)
     call append(radius_ids(q),value)
    end do
    graph%indptr(row+1)=used+1
   else
    if(preselected)then
     order=[(q,q=1,take)];selected=d(:take)
    else if(heap)then
     selected=d(:take)
     if(self%classmode_)then
      order=argkmin_order(d,take,huge(1),selected)
     else if(self%parameterized_)then
      ! sklearn's unfilled heap slot is -1 (zero in the one-based API).
      order=argkmin_order(d,take,m,selected,missing_index=0)
     else
      order=argkmin_order(d,take,m,selected)
     end if
    else
     order=pairwise_knn_order(d,take);selected=d(order)
    end if
    if(.not.preselected)then
     do q=1,take
      if(allocated(self%object_).and..not.ieee_is_nan(selected(q)))selected(q)=max(0._dp,selected(q))
      selected(q)=actual(self,selected(q))
     end do
    end if
    remove=0
    if(skip)then
     do q=1,take
      if(order(q)==0)cycle
      if(cols(order(q))/=row)cycle
      call require(remove==0,'duplicate selected self entries');remove=q
     end do
     if(remove==0)remove=1
    end if
    out=0
    do q=1,take
     if(q==remove)cycle
     out=out+1;distances(row,out)=selected(q);indices(row,out)=0
     if(order(q)>0)indices(row,out)=cols(order(q))
    end do
   end if
  end subroutine
 end subroutine
end module
