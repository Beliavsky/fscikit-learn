! sklearn 1.6.1 metrics/pairwise.py public distance dispatch (BSD-3-Clause).
! SciPy scalar distance formulas retain existing SciPy BSD attribution.
! Typed storage, immutable ownership and parameter adapters are original MIT.
module sklearn_pairwise_distances
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix
 use sklearn_euclidean,only:euclidean_distances
 use sklearn_manhattan,only:manhattan_distances
 use sklearn_pairwise_products,only:cosine_similarity
 use sklearn_kernel_dispatch,only:pairwise_kernels
 use sklearn_pairwise_reductions,only:row_view,get_row,get_haversine_row, &
  metric_kind,row_distance,extended_distance,parameter_distance
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 use,intrinsic::iso_c_binding,only:c_double
 implicit none
 private
 public::pairwise_distances,pairwise_distances_csr
 ! Internal data-derived parameter bridge; not re-exported by sklearn_metrics.
 public::pairwise_self_parameters,scipy_mahalanobis
 abstract interface
  function row_metric(x,y)result(value)
   import dp
   real(dp),intent(in)::x(:),y(:)
   real(dp)::value
  end function
 end interface
 interface
  ! Reuse the existing SciPy-wheel scalar power adapter; other targets use libm.
  function c_pow(x,y)bind(C,name='fsklearn_robust_pow')result(value)
   import c_double
   real(c_double),value::x,y
   real(c_double)::value
  end function
  function c_fma(x,y,z)bind(C,name='fma')result(value)
   import c_double
   real(c_double),value::x,y,z
   real(c_double)::value
  end function
 end interface
 interface pairwise_distances
  module procedure distances_dd,distances_ss,distances_sd,distances_ds
  module procedure callback_dd,callback_ss,callback_sd,callback_ds
 end interface
 interface pairwise_distances_csr
  module procedure precomputed_ss,precomputed_sd
 end interface
contains
 subroutine pairwise_self_parameters(x,metric,v,vi)
  real(dp),target,intent(in)::x(:,:)
  character(*),intent(in)::metric
  real(dp),allocatable,intent(out)::v(:),vi(:,:)
  type(row_view)::a
  real(dp)::mean_,total
  integer::i,j
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  allocate(v(0),vi(0,0))
  if(metric=='seuclidean')then
   deallocate(v);allocate(v(size(x,2)))
   do j=1,size(x,2)
    mean_=sum(x(:,j))/size(x,1);total=0
    do i=1,size(x,1)
     total=total+(x(i,j)-mean_)**2
    end do
    v(j)=total/real(size(x,1)-1,dp)
   end do
  else if(metric=='mahalanobis')then
   call require(size(x,2)>1,'automatic Mahalanobis covariance requires multiple features')
   a%dense=>x;a%n=size(x,1);a%p=size(x,2);vi=automatic_precision(a)
  end if
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end subroutine
 logical function same_inputs(a,b)result(same)
  type(row_view),intent(in)::a,b
  same=.false.
  if(associated(a%dense).and.associated(b%dense))same=associated(a%dense,b%dense)
  if(associated(a%sparse).and.associated(b%sparse))same=associated(a%sparse,b%sparse)
 end function
 integer function finite_option(value,deprecated)result(mode)
  class(*),intent(in)::value
  logical,optional,intent(in)::deprecated
  mode=-1
  select type(value)
  type is(logical)
   mode=0;if(value)mode=2
  type is(character(*))
   if(value=='allow-nan')mode=1
   if(present(deprecated))then
    if(deprecated.and.value=='deprecated')mode=3
   end if
  end select
  call require(mode>=0,'ensure_all_finite must be logical or allow-nan')
 end function
 integer function finite_mode(ensure_all_finite,force_all_finite)result(mode)
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  integer::old
  mode=2;old=3
  if(present(ensure_all_finite))mode=finite_option(ensure_all_finite)
  if(present(force_all_finite))old=finite_option(force_all_finite,.true.)
  if(old/=3)then
   call require(.not.present(ensure_all_finite),'pass only one finite-check option')
   mode=old
  end if
 end function
 subroutine check_input(a,mode,boolean)
  type(row_view),intent(in)::a
  integer,intent(in)::mode
  logical,optional,intent(in)::boolean
  logical::skip
  call require(a%n>0.and.a%p>0,'pairwise distances require nonempty samples and features')
  if(associated(a%sparse))call a%sparse%validate()
  skip=mode==0
  if(present(boolean))skip=skip.or.boolean
  if(skip)return
  if(associated(a%dense))then
   if(mode==1)then
    call require(all(ieee_is_finite(a%dense).or.ieee_is_nan(a%dense)),'pairwise input contains infinity')
   else
    call require(all(ieee_is_finite(a%dense)),'pairwise input contains NaN or infinity')
   end if
  else
   if(mode==1)then
    call require(all(ieee_is_finite(a%sparse%data).or.ieee_is_nan(a%sparse%data)),'pairwise CSR contains infinity')
   else
    call require(all(ieee_is_finite(a%sparse%data)),'pairwise CSR contains NaN or infinity')
   end if
  end if
 end subroutine
 ! OpenBLAS 0.3.29 getf2_k (UT Austin, 2009-2010) and dgemv_n_4/ddot
 ! (OpenBLAS Project, 2014). Retained BSD notices are in LICENSES/.
 real(dp)function strided_dot(a,b)result(total)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::first,second
  integer::i,whole
  first=0;second=0;whole=size(a)-mod(size(a),4)
  do i=1,whole,4
   first=first+c_fma(a(i),b(i),a(i+2)*b(i+2))
   second=second+c_fma(a(i+1),b(i+1),a(i+3)*b(i+3))
  end do
  do i=whole+1,size(a)
   first=c_fma(a(i),b(i),first)
  end do
  total=first+second
 end function
 subroutine factor_lu(a,piv)
  real(dp),intent(inout)::a(:,:)
  integer,intent(out)::piv(:)
  integer::n,i,j,k,t,whole,rows,local
  real(dp)::pivot,factor,total,part,old
  real(dp),allocatable::row(:)
  n=size(a,1);allocate(row(n))
  do j=1,n
   do i=1,j-1
    t=piv(i);old=a(i,j);a(i,j)=a(t,j);a(t,j)=old
   end do
   do i=2,j-1
    a(i,j)=a(i,j)-strided_dot(a(i,:i-1),a(:i-1,j))
   end do
   rows=n-j+1;whole=(j-1)-mod(j-1,4)
   do i=j,n
    local=i-j+1;old=a(i,j)
    if(local<=rows-mod(rows,4))then
     do k=1,whole,4
      part=c_fma(a(i,k),a(k,j),a(i,k+1)*a(k+1,j))
      part=c_fma(a(i,k+2),a(k+2,j),part)
      part=c_fma(a(i,k+3),a(k+3,j),part);old=old-part
     end do
     k=whole+1
     if(j-1-whole>=2)then
      part=c_fma(a(i,k),a(k,j),a(i,k+1)*a(k+1,j));old=old-part;k=k+2
     end if
     if(k<j)old=old-a(i,k)*a(k,j)
    else
     total=0
     do k=1,j-1
      total=c_fma(a(i,k),a(k,j),total)
     end do
     old=old-total
    end if
    a(i,j)=old
   end do
   t=j
   do i=j+1,n
    if(abs(a(i,j))>abs(a(t,j)))t=i
   end do
   piv(j)=t;pivot=a(t,j)
   call require(pivot/=0,'singular automatic Mahalanobis covariance')
   row(:j)=a(j,:j);a(j,:j)=a(t,:j);a(t,:j)=row(:j)
   if(abs(pivot)>=tiny(pivot))then
    factor=1._dp/pivot;a(j+1:,j)=a(j+1:,j)*factor
   else
    a(j+1:,j)=a(j+1:,j)/pivot
   end if
  end do
 end subroutine
 subroutine inverse_upper(a,b)
  real(dp),intent(in)::a(:,:)
  real(dp),intent(inout)::b(:,:)
  integer::n,remaining,width,lo,hi,k,i,j,bit
  real(dp)::factor,total
  n=size(a,1);remaining=n
  do bit=0,2
   width=2**bit
   if(.not.btest(mod(n,8),bit))cycle
   call solve_block(width)
  end do
  do while(remaining>0)
   call solve_block(8)
  end do
 contains
  subroutine solve_block(width)
   integer,intent(in)::width
   lo=remaining-width+1;hi=remaining
   do k=hi,lo,-1
    factor=1._dp/a(k,k);b(k,:)=b(k,:)*factor
    do i=lo,k-1
     do j=1,size(b,2)
      b(i,j)=c_fma(-a(i,k),b(k,j),b(i,j))
     end do
    end do
   end do
   do i=1,lo-1
    do j=1,size(b,2)
     total=0
     do k=lo,hi
      total=c_fma(a(i,k),b(k,j),total)
     end do
     b(i,j)=b(i,j)-total
    end do
   end do
   remaining=remaining-width
  end subroutine
 end subroutine
 real(dp)function scipy_mahalanobis(a,b,precision)result(value)
  real(dp),intent(in)::a(:),b(:),precision(:,:)
  real(dp)::delta(size(a)),product(size(a)),even,odd
  integer::i,k,whole
  delta=a-b;whole=size(a)-mod(size(a),2)
  ! SciPy distance_wrap's vectorized row dot has two independent lanes.
  do i=1,size(a)
   even=0;odd=0
   do k=1,whole,2
    even=even+delta(k)*precision(i,k)
    odd=odd+delta(k+1)*precision(i,k+1)
   end do
   product(i)=even+odd
   if(whole<size(a))product(i)=product(i)+delta(size(a))*precision(i,size(a))
  end do
  ! The final dot uses the same two-lane reduction as the matrix rows.
  even=0;odd=0
  do i=1,whole,2
   even=even+delta(i)*product(i)
   odd=odd+delta(i+1)*product(i+1)
  end do
  value=even+odd
  if(whole<size(a))value=value+delta(size(a))*product(size(a))
  value=sqrt(value)
 end function
 function automatic_precision(a)result(precision)
  type(row_view),intent(in)::a
  real(dp),allocatable::precision(:,:),centered(:,:),mean(:),cov(:,:),work(:,:),inv(:,:),row(:)
  integer::i,j,k,n
  n=a%p;allocate(mean(n),centered(a%n,n),row(n));mean=0
  do i=1,a%n
   mean=mean+a%dense(i,:)
  end do
  mean=mean/real(a%n,dp)
  do i=1,a%n
   centered(i,:)=a%dense(i,:)-mean
  end do
  if(all(ieee_is_finite(centered)))then
   cov=pairwise_kernels(transpose(centered),metric='linear')
  else
   ! The caller may explicitly disable finite checks. NumPy covariance then
   ! propagates nonfinite values without revalidating the intermediate data.
   cov=matmul(transpose(centered),centered)
  end if
  cov=cov*(1._dp/real(a%n-1,dp))
  work=cov;allocate(inv(n,n));inv=0
  do i=1,n
   inv(i,i)=1
  end do
  ! NumPy GESV uses pivoted LU, followed by triangular solves.
  block
   integer::piv(n)
   call factor_lu(work,piv)
   do k=1,n
    j=piv(k);row=inv(k,:);inv(k,:)=inv(j,:);inv(j,:)=row
   end do
  end block
  do k=1,n
   do i=k+1,n
    do j=1,n
     inv(i,j)=c_fma(-work(i,k),inv(k,j),inv(i,j))
    end do
   end do
  end do
  call inverse_upper(work,inv)
  precision=transpose(inv)
 end function
 subroutine spherical_row(a,i,sparse_route,row)
  type(row_view),intent(in)::a
  integer,intent(in)::i
  logical,intent(in)::sparse_route
  real(dp),intent(out)::row(:)
  if(associated(a%sparse))then
   call get_haversine_row(a,i,row)
  else if(sparse_route)then
   ! The mixed DistanceMetric path exposes all dense columns as a CSR buffer
   ! starting at zero, including explicit zeros, independently for each row.
   row=0;row(1)=a%dense(i,1)
   if(a%p>1)row(2)=a%dense(i,a%p)
  else
   row=a%dense(i,:)
  end if
 end subroutine
 function nan_matrix(x,y,same,squared,missing_values)result(d)
  real(dp),intent(in)::x(:,:),y(:,:)
  logical,intent(in)::same
  logical,optional,intent(in)::squared
  real(dp),optional,intent(in)::missing_values
  real(dp),allocatable::d(:,:)
  real(dp),allocatable,target::u(:,:),r(:,:)
  logical,allocatable::mx(:,:),my(:,:)
  real(dp)::marker
  integer::i,j,k
  logical::square
  marker=ieee_value(0._dp,ieee_quiet_nan);if(present(missing_values))marker=missing_values
  square=.false.;if(present(squared))square=squared
  u=x;r=y
  if(ieee_is_nan(marker))then
   mx=ieee_is_nan(u);my=ieee_is_nan(r)
  else
   call require(all(ieee_is_finite(u)).and.all(ieee_is_finite(r)),'non-NaN missing marker requires finite input')
   mx=u==marker;my=r==marker
  end if
  where(mx)u=0
  where(my)r=0
  if(same)then
   d=euclidean_distances(u,squared=.true.)
  else
   d=euclidean_distances(u,r,squared=.true.)
  end if
  d=d-pairwise_kernels(u*u,merge(1._dp,0._dp,my),metric='linear')
  d=d-pairwise_kernels(merge(1._dp,0._dp,mx),r*r,metric='linear')
  where(d<=0)d=0
  if(same)then
   do i=1,size(d,1)
    d(i,i)=0
   end do
  end if
  do j=1,size(d,2)
   do i=1,size(d,1)
    k=count(.not.mx(i,:).and..not.my(j,:))
    if(k==0)then
     d(i,j)=ieee_value(0._dp,ieee_quiet_nan)
    else
     d(i,j)=d(i,j)/real(k,dp)*size(x,2)
    end if
   end do
  end do
  if(.not.square)d=sqrt(d)
 end function
 subroutine check_precomputed(a,b,mode)
  type(row_view),intent(in)::a,b
  integer,intent(in)::mode
  call check_input(a,mode);call check_input(b,mode)
  call require(a%p==b%n,'precomputed columns must equal reference sample count')
  if(associated(a%dense))then
   if(.not.any(ieee_is_nan(a%dense)))call require(all(a%dense>=0),'precomputed distances must be nonnegative')
  else
   if(.not.any(ieee_is_nan(a%sparse%data))) &
    call require(all(a%sparse%data>=0),'precomputed distances must be nonnegative')
  end if
 end subroutine
 function builtin(a,b,same,kind,squared,missing_values,x_norm_squared,y_norm_squared)result(d)
  type(row_view),intent(in)::a,b
  logical,intent(in)::same
  integer,intent(in)::kind
  logical,optional,intent(in)::squared
  real(dp),optional,intent(in)::missing_values
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..)
  real(dp),allocatable::d(:,:)
  integer::i
  if(kind==8)then
   call require(associated(a%dense).and.associated(b%dense),'nan_euclidean requires dense inputs')
   if(same)then
    d=nan_matrix(a%dense,a%dense,.true.,squared,missing_values)
   else
    d=nan_matrix(a%dense,b%dense,.false.,squared,missing_values)
   end if
   return
  end if
  if(associated(a%dense))then
   if(associated(b%dense))then
    select case(kind)
    case(1,3)
     if(same)then
      d=euclidean_distances(a%dense,squared=squared,x_norm_squared=x_norm_squared,y_norm_squared=y_norm_squared)
     else
      d=euclidean_distances(a%dense,b%dense,squared=squared,x_norm_squared=x_norm_squared,y_norm_squared=y_norm_squared)
     end if
    case(4);d=manhattan_distances(a%dense,b%dense)
    case(7);d=cosine_similarity(a%dense,b%dense)
    end select
   else
    select case(kind)
    case(1,3);d=euclidean_distances(a%dense,b%sparse,squared=squared, &
      x_norm_squared=x_norm_squared,y_norm_squared=y_norm_squared)
    case(4);d=manhattan_distances(a%dense,b%sparse)
    case(7);d=cosine_similarity(a%dense,b%sparse)
    end select
   end if
  else
   if(associated(b%dense))then
    select case(kind)
    case(1,3);d=euclidean_distances(a%sparse,b%dense,squared=squared, &
      x_norm_squared=x_norm_squared,y_norm_squared=y_norm_squared)
    case(4);d=manhattan_distances(a%sparse,b%dense)
    case(7);d=cosine_similarity(a%sparse,b%dense)
    end select
   else
    select case(kind)
    case(1,3)
     if(same)then
      d=euclidean_distances(a%sparse,squared=squared,x_norm_squared=x_norm_squared,y_norm_squared=y_norm_squared)
     else
      d=euclidean_distances(a%sparse,b%sparse,squared=squared,x_norm_squared=x_norm_squared,y_norm_squared=y_norm_squared)
     end if
    case(4);d=manhattan_distances(a%sparse,b%sparse)
    case(7);d=cosine_similarity(a%sparse,b%sparse)
    end select
   end if
  end if
  if(kind==7)then
   d=1-d
   where(d<0)d=0
   where(d>2)d=2
   if(same)then
    do i=1,a%n
     d(i,i)=0
    end do
   end if
  end if
 end function
 function calculate(a,b,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared, &
   ensure_all_finite,force_all_finite,callback)result(d)
  type(row_view),intent(in)::a,b
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),v(:),vi(:,:),missing_values
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..),ensure_all_finite,force_all_finite
  procedure(row_metric),optional::callback
  real(dp),allocatable::d(:,:),u(:),r(:),variance(:),precision(:,:)
  real(dp)::power,value,diff,total,den,mean_
  logical::flags(size(ieee_all)),modes(size(ieee_all)),same,boolean
  logical,allocatable::mask(:)
  integer::kind,mode,i,j,k
  character(:),allocatable::name
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  mode=finite_mode(ensure_all_finite,force_all_finite);same=same_inputs(a,b)
  name='euclidean';if(present(metric))name=trim(metric)
  kind=0
  if(.not.present(callback))then
   select case(name)
   case('precomputed');kind=-1
   case('matching');kind=13
   case('euclidean','l2','l1','manhattan','cityblock','braycurtis','canberra','chebyshev','correlation','cosine', &
        'dice','hamming','jaccard','mahalanobis','minkowski','rogerstanimoto','russellrao','seuclidean', &
        'sokalsneath','sqeuclidean','yule','nan_euclidean','haversine','sokalmichener')
    kind=metric_kind(name)
   case default;call require(.false.,'unsupported pairwise distance metric')
   end select
  end if
  boolean=kind>=14.and.kind<=20
  if(kind==-1)then
   call require(associated(a%dense),'use pairwise_distances_csr for sparse precomputed output')
   call check_precomputed(a,b,mode);d=a%dense
  else
   if(any(kind==[1,3,4,7,9]))then
    call check_input(a,2);call check_input(b,2)
   else if(kind==8)then
    call check_input(a,1);call check_input(b,1)
   else
    call check_input(a,mode,boolean);call check_input(b,mode,boolean)
   end if
   call require(a%p==b%p,'pairwise distance feature counts differ')
   if(kind/=0.and..not.any(kind==[1,3,4,7,9])) &
    call require(associated(a%dense).and.associated(b%dense),'SciPy distance metrics require dense inputs')
   if(present(p).or.present(w))call require(kind==6,'p and w require Minkowski distance')
   if(present(v))call require(kind==22,'V requires standardized Euclidean distance')
   if(present(vi))call require(kind==23,'VI requires Mahalanobis distance')
   if(present(squared))call require(any(kind==[1,3,8]),'squared requires Euclidean or NaN Euclidean distance')
   if(present(missing_values))call require(kind==8,'missing_values requires NaN Euclidean distance')
   if(present(x_norm_squared).or.present(y_norm_squared)) &
    call require(kind==1.or.kind==3,'norm hints require Euclidean distance')
   if(any(kind==[1,3,4,7,8]))then
    d=builtin(a,b,same,kind,squared,missing_values,x_norm_squared,y_norm_squared)
   else
    power=2;if(present(p))power=p
    if(present(w))then
     call require(size(w)==a%p,'Minkowski weight count differs from features')
     call require(.not.any(w<0),'Minkowski weights must be nonnegative')
    end if
    if(kind==9)then
     if(.not.associated(a%sparse).and..not.associated(b%sparse))then
      call require(a%p==2,'haversine requires two features')
     end if
    end if
    if(kind==22)then
     if(present(v))then
      call require(size(v)==a%p,'V count differs from features');variance=v
     else
      call require(same,'seuclidean requires V for distinct inputs')
      allocate(variance(a%p))
      do k=1,a%p
       mean_=sum(a%dense(:,k))/a%n;total=0
       do i=1,a%n
        total=total+(a%dense(i,k)-mean_)**2
       end do
       variance(k)=total/real(a%n-1,dp)
      end do
     end if
    end if
    allocate(precision(0,0))
    if(kind==23)then
     deallocate(precision)
     if(present(vi))then
      call require(all(shape(vi)==[a%p,a%p]),'VI shape differs from features');precision=vi
     else
      call require(same,'mahalanobis requires VI for distinct inputs')
      call require(a%p>1,'automatic Mahalanobis covariance requires multiple features')
      precision=automatic_precision(a)
     end if
    end if
    allocate(d(a%n,b%n),u(merge(2,a%p,kind==9)),r(merge(2,a%p,kind==9)),mask(a%p));mask=.true.
    do i=1,a%n
     if(kind==9)then
      call spherical_row(a,i,associated(a%sparse).or.associated(b%sparse),u)
     else
      call get_row(a,i,u)
     end if
     if(boolean)u=merge(1._dp,0._dp,u/=0)
     do j=1,b%n
      if(present(callback).and.same.and.j<=i)cycle
      if(same.and.kind/=0.and.kind/=9.and.i==j)then
       d(i,j)=0;cycle
      end if
      if(kind==9)then
       call spherical_row(b,j,associated(a%sparse).or.associated(b%sparse),r)
      else
       call get_row(b,j,r)
      end if
      if(boolean)r=merge(1._dp,0._dp,r/=0)
      value=0
      if(present(callback))then
       value=callback(u,r)
       if(same)value=value+0._dp ! Source symmetrizes by adding an initially zero transpose.
      else
       select case(kind)
       case(2)
        do k=1,a%p
         diff=u(k)-r(k);value=value+diff*diff
        end do
       case(5)
        do k=1,a%p
         diff=abs(u(k)-r(k));if(diff>value)value=diff
        end do
       case(6)
        if(.not.ieee_is_finite(power).and..not.ieee_is_nan(power))then
         do k=1,a%p
          if(present(w))then
           if(.not.(w(k)>0))cycle
          end if
          diff=abs(u(k)-r(k));if(diff>value)value=diff
         end do
        else
         do k=1,a%p
          diff=c_pow(abs(u(k)-r(k)),power)
          if(present(w))diff=diff*w(k)
          value=value+diff
         end do
         value=c_pow(value,1._dp/power)
        end if
       case(9);value=2*asin(sqrt(row_distance(u,r,9,2._dp,.false.,.false.,.false.)))
       case(10)
        den=0
        do k=1,a%p
         value=value+abs(u(k)-r(k));den=den+abs(u(k)+r(k))
        end do
        value=value/den
       case(11)
        do k=1,a%p
         diff=abs(u(k)-r(k));den=abs(u(k))+abs(r(k))
         if(.not.(diff==0.and.den==0))value=value+diff/den
        end do
       case(12:20);value=extended_distance(u,r,kind,.false.,.false.,mask,mask)
       case(22);value=sqrt(parameter_distance(u,r,22,power,v=variance,vi=precision))
       case(23);value=scipy_mahalanobis(u,r,precision)
       end select
      end if
      d(i,j)=value
      if(present(callback).and.same)d(j,i)=value
     end do
    end do
    if(present(callback).and.same)then
     do i=1,a%n
      call get_row(a,i,u);d(i,i)=callback(u,u)
     end do
    end if
   end if
  end if
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function distances_dd(x,y,metric,p,squared,w,v,vi,missing_values, &
   x_norm_squared,y_norm_squared,ensure_all_finite,force_all_finite)result(d)
  real(dp),target,intent(in)::x(:,:)
  real(dp),target,optional,intent(in)::y(:,:)
  real(dp),allocatable::d(:,:)
  type(row_view)::a,b
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),v(:),vi(:,:),missing_values
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..)
  a%dense=>x;a%n=size(x,1);a%p=size(x,2)
  b=a
  if(present(y))then
  b%dense=>y;b%n=size(y,1);b%p=size(y,2)
  end if
  d=calculate(a,b,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared, &
    ensure_all_finite,force_all_finite)
 end function
 function distances_ss(x,y,metric,p,squared,w,v,vi,missing_values, &
   x_norm_squared,y_norm_squared,ensure_all_finite,force_all_finite)result(d)
  type(csr_matrix),target,intent(in)::x
  type(csr_matrix),target,optional,intent(in)::y
  real(dp),allocatable::d(:,:)
  type(row_view)::a,b
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),v(:),vi(:,:),missing_values
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..)
  a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
  b=a
  if(present(y))then
  b%sparse=>y;b%n=y%n_rows;b%p=y%n_cols
  end if
  d=calculate(a,b,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared, &
    ensure_all_finite,force_all_finite)
 end function
 function distances_sd(x,y,metric,p,squared,w,v,vi,missing_values, &
   x_norm_squared,y_norm_squared,ensure_all_finite,force_all_finite)result(d)
  type(csr_matrix),target,intent(in)::x
  real(dp),target,intent(in)::y(:,:)
  real(dp),allocatable::d(:,:)
  type(row_view)::a,b
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),v(:),vi(:,:),missing_values
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..)
  a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
  b=a
  nullify(b%sparse)
  b%dense=>y;b%n=size(y,1);b%p=size(y,2)
  d=calculate(a,b,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared, &
    ensure_all_finite,force_all_finite)
 end function
 function distances_ds(x,y,metric,p,squared,w,v,vi,missing_values, &
   x_norm_squared,y_norm_squared,ensure_all_finite,force_all_finite)result(d)
  real(dp),target,intent(in)::x(:,:)
  type(csr_matrix),target,intent(in)::y
  real(dp),allocatable::d(:,:)
  type(row_view)::a,b
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  character(*),optional,intent(in)::metric
  real(dp),optional,intent(in)::p,w(:),v(:),vi(:,:),missing_values
  logical,optional,intent(in)::squared
  class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..)
  a%dense=>x;a%n=size(x,1);a%p=size(x,2)
  b=a
  nullify(b%dense)
  b%sparse=>y;b%n=y%n_rows;b%p=y%n_cols
  d=calculate(a,b,metric,p,squared,w,v,vi,missing_values,x_norm_squared,y_norm_squared, &
    ensure_all_finite,force_all_finite)
 end function
 function callback_dd(x,y,metric,ensure_all_finite,force_all_finite)result(d)
  real(dp),target,intent(in)::x(:,:)
  real(dp),target,optional,intent(in)::y(:,:)
  real(dp),allocatable::d(:,:)
  type(row_view)::a,b
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  procedure(row_metric)::metric
  a%dense=>x;a%n=size(x,1);a%p=size(x,2)
  b=a
  if(present(y))then
  b%dense=>y;b%n=size(y,1);b%p=size(y,2)
  end if
  d=calculate(a,b,ensure_all_finite=ensure_all_finite,force_all_finite=force_all_finite,callback=metric)
 end function
 function callback_ss(x,y,metric,ensure_all_finite,force_all_finite)result(d)
  type(csr_matrix),target,intent(in)::x
  type(csr_matrix),target,optional,intent(in)::y
  real(dp),allocatable::d(:,:)
  type(row_view)::a,b
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  procedure(row_metric)::metric
  a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
  b=a
  if(present(y))then
  b%sparse=>y;b%n=y%n_rows;b%p=y%n_cols
  end if
  d=calculate(a,b,ensure_all_finite=ensure_all_finite,force_all_finite=force_all_finite,callback=metric)
 end function
 function callback_sd(x,y,metric,ensure_all_finite,force_all_finite)result(d)
  type(csr_matrix),target,intent(in)::x
  real(dp),target,intent(in)::y(:,:)
  real(dp),allocatable::d(:,:)
  type(row_view)::a,b
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  procedure(row_metric)::metric
  a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
  b=a
  nullify(b%sparse)
  b%dense=>y;b%n=size(y,1);b%p=size(y,2)
  d=calculate(a,b,ensure_all_finite=ensure_all_finite,force_all_finite=force_all_finite,callback=metric)
 end function
 function callback_ds(x,y,metric,ensure_all_finite,force_all_finite)result(d)
  real(dp),target,intent(in)::x(:,:)
  type(csr_matrix),target,intent(in)::y
  real(dp),allocatable::d(:,:)
  type(row_view)::a,b
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  procedure(row_metric)::metric
  a%dense=>x;a%n=size(x,1);a%p=size(x,2)
  b=a
  nullify(b%dense)
  b%sparse=>y;b%n=y%n_rows;b%p=y%n_cols
  d=calculate(a,b,ensure_all_finite=ensure_all_finite,force_all_finite=force_all_finite,callback=metric)
 end function
 function precomputed_ss(x,y,metric,ensure_all_finite,force_all_finite)result(d)
  type(csr_matrix),target,intent(in)::x
  type(csr_matrix),target,optional,intent(in)::y
  character(*),optional,intent(in)::metric
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  type(csr_matrix)::d
  type(row_view)::a,b
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  integer::mode
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  if(present(metric))call require(metric=='precomputed','sparse return requires precomputed distance')
  mode=finite_mode(ensure_all_finite,force_all_finite)
  a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
  b=a
  if(present(y))then
  b%sparse=>y;b%n=y%n_rows;b%p=y%n_cols
  end if
  call check_precomputed(a,b,mode);d=x
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function precomputed_sd(x,y,metric,ensure_all_finite,force_all_finite)result(d)
  type(csr_matrix),target,intent(in)::x
  real(dp),target,intent(in)::y(:,:)
  character(*),optional,intent(in)::metric
  class(*),optional,intent(in)::ensure_all_finite,force_all_finite
  type(csr_matrix)::d
  type(row_view)::a,b
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  integer::mode
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  if(present(metric))call require(metric=='precomputed','sparse return requires precomputed distance')
  mode=finite_mode(ensure_all_finite,force_all_finite)
  a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
  b=a
  nullify(b%sparse)
  b%dense=>y;b%n=size(y,1);b%p=size(y,2)
  call check_precomputed(a,b,mode);d=x
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
end module
