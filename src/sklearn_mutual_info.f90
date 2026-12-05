! sklearn 1.6.1 feature_selection/_mutual_info.py and
! _univariate_selection.py, metrics/cluster/_supervised.py (BSD-3-Clause).
! Kraskov, Stogbauer & Grassberger (2004); Ross (2014).
! See THIRD_PARTY_NOTICES.md and retained upstream licenses.
module sklearn_mutual_info
  use sklearn_mutual_information_score,only:mutual_info_score
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_csr,csr_active_prefix,validate_compressed_storage
  use sklearn_boosting_loss,only:boosting_sum
  use sklearn_count_dot,only:count_dot_real
  use sklearn_ieee_math,only:ieee_difference,ieee_product,ieee_quotient
  use,intrinsic::ieee_exceptions
  use sklearn_common, only: dp,require,check_xy,check_x
  use sklearn_legacy_rng, only: legacy_random_state
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value, &
    ieee_quiet_nan,ieee_positive_inf,ieee_next_after
  implicit none
  private
  public :: mutual_info_classif,mutual_info_regression,r_regression,mutual_info_score
  interface r_regression
    module procedure r_regression_dense,r_regression_csr,r_regression_csc
  end interface
  interface mutual_info_classif
    module procedure classif_mask,classif_scalar,classif_indices
  end interface
  interface mutual_info_regression
    module procedure regression_mask,regression_scalar,regression_indices
  end interface
contains
  recursive real(dp) function numpy_sum(values) result(total)
    ! NumPy 2.2.6 _core/src/umath/loops_utils.h.src real pairwise reduction.
    ! BSD notice retained in LICENSES/numpy-COPYING.
    real(dp), intent(in) :: values(:)
    real(dp) :: partial(8)
    integer :: n,i,split,whole
    n=size(values)
    if(n<8) then
      total=-0._dp
      do i=1,n
        total=total+values(i)
      end do
    else if(n<=128) then
      partial=values(:8); whole=n-mod(n,8)
      do i=9,whole,8
        partial=partial+values(i:i+7)
      end do
      total=((partial(1)+partial(2))+(partial(3)+partial(4))) &
        +((partial(5)+partial(6))+(partial(7)+partial(8)))
      do i=whole+1,n
        total=total+values(i)
      end do
    else
      split=n/2; split=split-mod(split,8)
      total=numpy_sum(values(:split))+numpy_sum(values(split+1:))
    end if
  end function
  function classif_mask(x,y,discrete_features,n_neighbors,random_state) result(scores)
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    logical, intent(in), optional :: discrete_features(:)
    integer, intent(in), optional :: n_neighbors,random_state
    real(dp), allocatable :: scores(:)
    scores=estimate_mi(x,real(y,dp),.true.,discrete_features,n_neighbors,random_state)
  end function
  function classif_scalar(x,y,discrete_features,n_neighbors,random_state) result(scores)
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    logical, intent(in) :: discrete_features
    integer, intent(in), optional :: n_neighbors,random_state
    real(dp), allocatable :: scores(:)
    scores=classif_mask(x,y,spread(discrete_features,1,size(x,2)),n_neighbors,random_state)
  end function
  function classif_indices(x,y,discrete_features,n_neighbors,random_state) result(scores)
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:),discrete_features(:)
    integer, intent(in), optional :: n_neighbors,random_state
    real(dp), allocatable :: scores(:)
    scores=classif_mask(x,y,index_mask(size(x,2),discrete_features),n_neighbors,random_state)
  end function
  function regression_mask(x,y,discrete_features,n_neighbors,random_state) result(scores)
    real(dp), intent(in) :: x(:,:),y(:)
    logical, intent(in), optional :: discrete_features(:)
    integer, intent(in), optional :: n_neighbors,random_state
    real(dp), allocatable :: scores(:)
    scores=estimate_mi(x,y,.false.,discrete_features,n_neighbors,random_state)
  end function
  function regression_scalar(x,y,discrete_features,n_neighbors,random_state) result(scores)
    real(dp), intent(in) :: x(:,:),y(:)
    logical, intent(in) :: discrete_features
    integer, intent(in), optional :: n_neighbors,random_state
    real(dp), allocatable :: scores(:)
    scores=regression_mask(x,y,spread(discrete_features,1,size(x,2)),n_neighbors,random_state)
  end function
  function regression_indices(x,y,discrete_features,n_neighbors,random_state) result(scores)
    real(dp), intent(in) :: x(:,:),y(:)
    integer, intent(in) :: discrete_features(:)
    integer, intent(in), optional :: n_neighbors,random_state
    real(dp), allocatable :: scores(:)
    scores=regression_mask(x,y,index_mask(size(x,2),discrete_features),n_neighbors,random_state)
  end function
  function index_mask(p,indices) result(mask)
    integer, intent(in) :: p,indices(:)
    logical :: mask(p)
    integer :: i
    call require(size(indices)>0,'MI discrete feature indices must be nonempty')
    call require(all(indices>=1).and.all(indices<=p),'MI discrete feature index outside [1,P]')
    mask=.false.
    do i=1,size(indices)
      mask(indices(i))=.true.
    end do
  end function
  subroutine scale_column(values,array_scale)
    real(dp), intent(inout) :: values(:)
    logical, intent(in) :: array_scale
    real(dp) :: deviation,mean
    mean=numpy_sum(values)/size(values); deviation=sqrt(numpy_sum((values-mean)**2)/size(values))
    if(array_scale) then
      if(deviation<10*epsilon(1._dp)) deviation=1
    else
      if(deviation==0) deviation=1
    end if
    values=values/deviation
  end subroutine
  function estimate_mi(x,y,discrete_target,discrete_features,n_neighbors,random_state) result(scores)
    real(dp), intent(in) :: x(:,:),y(:)
    logical, intent(in) :: discrete_target
    logical, intent(in), optional :: discrete_features(:)
    integer, intent(in), optional :: n_neighbors,random_state
    real(dp), allocatable :: scores(:),work(:,:),target(:),noise_scale(:),harmonic(:)
    logical :: discrete(size(x,2))
    type(legacy_random_state) :: rng
    integer :: k,seed,n,p,i,j
    call check_xy(x,size(y)); call check_x(reshape(y,[size(y),1]))
    n=size(y); p=size(x,2); k=3; seed=0
    if(present(n_neighbors)) k=n_neighbors
    if(present(random_state)) seed=random_state
    call require(k>0,'MI n_neighbors must be positive')
    call require(seed>=0,'MI seed must be nonnegative')
    discrete=.false.
    if(present(discrete_features)) then
      call require(size(discrete_features)==p,'MI discrete feature mask length mismatch')
      discrete=discrete_features
    end if
    if(.not.discrete_target.and.any(.not.discrete)) call require(k<n,'MI continuous neighbors must be less than N')
    work=x; target=y; allocate(scores(p),noise_scale(p),harmonic(n)); noise_scale=0
    harmonic(1)=0
    do i=2,n
      harmonic(i)=harmonic(i-1)+1._dp/(i-1)
    end do
    call rng%seed(seed)
    do j=1,p
      if(discrete(j)) cycle
      call scale_column(work(:,j),.true.)
      noise_scale(j)=1.e-10_dp*max(1._dp,numpy_sum(abs(work(:,j)))/n)
    end do
    ! NumPy's (N,continuous_features) Gaussian array is drawn in C order.
    do i=1,n
      do j=1,p
        if(.not.discrete(j)) work(i,j)=work(i,j)+noise_scale(j)*rng%normal()
      end do
    end do
    if(.not.discrete_target) then
      call scale_column(target,.false.)
      noise_scale(1)=1.e-10_dp*max(1._dp,numpy_sum(abs(target))/n)
      do i=1,n
        target(i)=target(i)+noise_scale(1)*rng%normal()
      end do
    end if
    call require(all(ieee_is_finite(work)).and.all(ieee_is_finite(target)),'MI scaled data must be finite')
    do j=1,p
      if(discrete(j).and.discrete_target) then
        scores(j)=discrete_mi(work(:,j),target)
      else if(discrete(j)) then
        scores(j)=continuous_discrete(target,work(:,j),k,harmonic)
      else if(discrete_target) then
        scores(j)=continuous_discrete(work(:,j),target,k,harmonic)
      else
        scores(j)=continuous_mi(work(:,j),target,k,harmonic)
      end if
    end do
  end function
  real(dp) function kth_distance(values,k) result(value)
    real(dp), intent(inout) :: values(:)
    integer, intent(in) :: k
    integer :: left,right,i,j
    real(dp) :: pivot,temp
    left=1; right=size(values)
    do while(left<right)
      pivot=values(left+(right-left)/2); i=left; j=right
      do
        do while(values(i)<pivot)
          i=i+1
        end do
        do while(values(j)>pivot)
          j=j-1
        end do
        if(i>j) exit
        temp=values(i); values(i)=values(j); values(j)=temp; i=i+1; j=j-1
        if(i>j) exit
      end do
      if(k<=j) then
        right=j
      else if(k>=i) then
        left=i
      else
        exit
      end if
    end do
    value=values(k)
  end function
  real(dp) function continuous_mi(x,y,k,harmonic) result(value)
    real(dp), intent(in) :: x(:),y(:),harmonic(:)
    integer, intent(in) :: k
    real(dp) :: distances(size(x)-1),radius,total_x,total_y
    integer :: n,i,j,q,nx,ny
    n=size(x); total_x=0; total_y=0
    do i=1,n
      q=0
      do j=1,n
        if(i==j) cycle
        q=q+1; distances(q)=max(abs(x(i)-x(j)),abs(y(i)-y(j)))
      end do
      radius=kth_distance(distances,k); radius=ieee_next_after(radius,0._dp)
      nx=count(abs(x-x(i))<=radius); ny=count(abs(y-y(i))<=radius)
      total_x=total_x+harmonic(nx); total_y=total_y+harmonic(ny)
    end do
    value=max(0._dp,harmonic(n)+harmonic(k)-total_x/n-total_y/n)
  end function
  subroutine category_codes(values,codes,frequencies)
    real(dp), intent(in) :: values(:)
    integer, allocatable, intent(out) :: codes(:),frequencies(:)
    real(dp) :: levels(size(values))
    integer :: i,j,nlevels
    allocate(codes(size(values)),frequencies(size(values))); frequencies=0; nlevels=0
    do i=1,size(values)
      do j=1,nlevels
        if(values(i)==levels(j)) exit
      end do
      if(j>nlevels) then
        nlevels=j; levels(j)=values(i)
      end if
      codes(i)=j; frequencies(j)=frequencies(j)+1
    end do
    frequencies=frequencies(:nlevels)
  end subroutine
  real(dp) function continuous_discrete(c,d,k,harmonic) result(value)
    real(dp), intent(in) :: c(:),d(:),harmonic(:)
    integer, intent(in) :: k
    integer, allocatable :: codes(:),frequencies(:)
    real(dp) :: distances(size(c)-1),radius,total,squared,middle
    integer :: i,j,q,ki,mi,retained
    call category_codes(d,codes,frequencies)
    retained=count(frequencies(codes)>1)
    call require(retained>0,'MI continuous-discrete estimation needs repeated labels')
    total=0
    do i=1,size(c)
      if(frequencies(codes(i))==1) cycle
      ki=min(k,frequencies(codes(i))-1); q=0
      do j=1,size(c)
        if(i==j.or.codes(i)/=codes(j)) cycle
        q=q+1
        if(ki>=frequencies(codes(i))/2) then
          ! Source auto-selects brute force here: ArgKmin's ordered Gram terms.
          squared=c(i)*c(i); middle=-2*c(i)*c(j); squared=squared+middle
          squared=squared+c(j)*c(j); distances(q)=sqrt(max(0._dp,squared))
        else
          distances(q)=sqrt((c(i)-c(j))**2)
        end if
      end do
      radius=kth_distance(distances(:q),ki); radius=ieee_next_after(radius,0._dp)
      mi=count((c-c(i))**2<=radius**2.and.frequencies(codes)>1)
      total=total+harmonic(ki)-harmonic(frequencies(codes(i)))-harmonic(mi)
    end do
    value=max(0._dp,harmonic(retained)+total/retained)
  end function
  real(dp) function discrete_mi(x,y) result(value)
    real(dp), intent(in) :: x(:),y(:)
    integer, allocatable :: cx(:),cy(:),fx(:),fy(:)
    integer :: px(size(x)),py(size(x)),joint(size(x)),i,j,n,pairs
    real(dp) :: mass,term,logn
    value=0; n=size(x)
    if(n==0) return
    call category_codes(x,cx,fx); call category_codes(y,cy,fy)
    if(size(fx)==1.or.size(fy)==1) return
    pairs=0; joint=0; logn=log(real(n,dp))
    do i=1,n
      do j=1,pairs
        if(px(j)==cx(i).and.py(j)==cy(i)) exit
      end do
      if(j>pairs) then
        pairs=j; px(j)=cx(i); py(j)=cy(i)
      end if
      joint(j)=joint(j)+1
    end do
    do j=1,pairs
      mass=real(joint(j),dp)/n
      term=mass*(log(real(joint(j),dp))-logn) &
        +mass*(-log(real(fx(px(j)),dp)*real(fy(py(j)),dp))+2*logn)
      if(abs(term)>=epsilon(1._dp)) value=value+term
    end do
    value=max(0._dp,value)
  end function
  function r_regression_dense(x,y,center,force_finite)result(scores)
    real(dp),intent(in)::x(:,:),y(:)
    logical,optional,intent(in)::center,force_finite
    real(dp),allocatable::scores(:),target(:)
    real(dp)::variance,numerator,norm_y,value,mean_y,mean_x,total
    type(ieee_status_type)::status
    logical::centered,finite
    integer::i,j,n
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call check_xy(x,size(y));call check_x(reshape(y,[size(y),1]))
    centered=.true.;finite=.true.;if(present(center))centered=center;if(present(force_finite))finite=force_finite
    n=size(y);target=y
    if(centered)then
      mean_y=ieee_quotient(ieee_difference(0._dp,-boosting_sum(y)),real(n,dp))
      do i=1,n;target(i)=ieee_difference(y(i),mean_y);end do
    end if
    norm_y=sqrt(count_dot_real(target,target,1,.false.));allocate(scores(size(x,2)))
    do j=1,size(x,2)
      variance=0;numerator=0;total=0
      do i=1,n
        variance=ieee_difference(variance,-ieee_product(x(i,j),x(i,j)))
        numerator=ieee_difference(numerator,-ieee_product(target(i),x(i,j)))
        total=ieee_difference(total,-x(i,j))
      end do
      if(centered)then
        if(size(x,2)==1)total=ieee_difference(0._dp,-boosting_sum(x(:,j)))
        mean_x=ieee_quotient(total,real(n,dp))
        variance=ieee_difference(variance,ieee_product(real(n,dp),ieee_product(mean_x,mean_x)))
      end if
      value=ieee_quotient(numerator,sqrt(variance));value=ieee_quotient(value,norm_y)
      if(finite.and.ieee_is_nan(value))value=0
      scores(j)=value
    end do
    call ieee_set_status(status)
  end function
  function sparse_correlation(columns,y,csr_order,center,force_finite)result(scores)
    ! sklearn 1.6.1 _univariate_selection.r_regression; SciPy 1.15.3
    ! compressed mean/reduceat; existing NumPy/OpenBLAS BSD notices apply.
    type(csc_matrix),intent(in)::columns
    real(dp),intent(in)::y(:)
    logical,intent(in)::csr_order,center,force_finite
    real(dp),allocatable::scores(:),target(:),terms(:)
    real(dp)::mean_y,norm_y,mean_x,norm2,numerator,fraction,value,scaled
    integer::j,t,first,last
    target=y
    if(center)then
      mean_y=ieee_quotient(ieee_difference(0._dp,-boosting_sum(y)),real(size(y),dp))
      do t=1,size(y);target(t)=ieee_difference(y(t),mean_y);end do
    end if
    ! NumPy linalg.norm's contiguous real64 dot, portable single-thread order.
    norm_y=sqrt(count_dot_real(target,target,1,.false.))
    fraction=ieee_quotient(1._dp,real(columns%n_rows,dp));allocate(scores(columns%n_cols))
    do j=1,columns%n_cols
      first=columns%indptr(j);last=columns%indptr(j+1)-1;norm2=0;numerator=0;mean_x=0
      if(center)then
        if(csr_order)then
          do t=first,last
            scaled=ieee_product(columns%data(t),fraction);mean_x=ieee_difference(mean_x,-scaled)
          end do
        else if(last>=first)then
          allocate(terms(last-first+1))
          do t=first,last;terms(t-first+1)=ieee_product(columns%data(t),fraction);end do
          mean_x=terms(1)
          if(size(terms)>1)mean_x=ieee_difference(mean_x,-boosting_sum(terms(2:)))
          deallocate(terms)
        end if
      end if
      do t=first,last
        norm2=ieee_difference(norm2,-ieee_product(columns%data(t),columns%data(t)))
        numerator=ieee_difference(numerator,-ieee_product(columns%data(t),target(columns%indices(t))))
      end do
      if(center)norm2=ieee_difference(norm2,ieee_product(real(columns%n_rows,dp),ieee_product(mean_x,mean_x)))
      value=ieee_quotient(numerator,sqrt(norm2));value=ieee_quotient(value,norm_y)
      ! Source only replaces NaNs; signed infinite correlations survive.
      if(force_finite.and.ieee_is_nan(value))value=0
      scores(j)=value
    end do
  end function
  function r_regression_csr(x,y,center,force_finite)result(scores)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    logical,optional,intent(in)::center,force_finite
    real(dp),allocatable::scores(:)
    type(csc_matrix)::columns
    type(csr_matrix)::rows
    type(ieee_status_type)::status
    logical::centered,finite
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
    call require(x%n_rows>0.and.x%n_cols>0,'regression X must be nonempty')
    call require(x%n_rows==size(y),'regression target count mismatch')
    call require(all(ieee_is_finite(x%data)).and.all(ieee_is_finite(y)),'regression input contains nonfinite values')
    centered=.true.;finite=.true.;if(present(center))centered=center;if(present(force_finite))finite=force_finite
    rows=csr_active_prefix(x);columns=csc_from_csr(rows);scores=sparse_correlation(columns,y,.true.,centered,finite)
    call ieee_set_status(status)
  end function
  function r_regression_csc(x,y,center,force_finite)result(scores)
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    logical,optional,intent(in)::center,force_finite
    real(dp),allocatable::scores(:)
    type(ieee_status_type)::status
    logical::centered,finite
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call x%validate();call require(x%n_rows>0.and.x%n_cols>0,'regression X must be nonempty')
    call require(x%n_rows==size(y),'regression target count mismatch')
    call require(all(ieee_is_finite(x%data)).and.all(ieee_is_finite(y)),'regression input contains nonfinite values')
    centered=.true.;finite=.true.;if(present(center))centered=center;if(present(force_finite))finite=force_finite
    scores=sparse_correlation(x,y,.false.,centered,finite)
    call ieee_set_status(status)
  end function
end module
