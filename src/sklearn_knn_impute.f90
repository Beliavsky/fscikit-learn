! Imputation contracts: sklearn 1.6.1 impute/_knn.py and _base.py MissingIndicator.
! BSD-3-Clause attribution retained in LICENSES/scikit-learn-COPYING.
module sklearn_knn_impute
  use sklearn_common, only: dp,require
  use sklearn_pairwise_distances,only:pairwise_distances
  use sklearn_numpy_ordering,only:numpy_argpartition
  use,intrinsic::iso_fortran_env,only:int64
  use, intrinsic :: ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public :: knn_imputer,missing_indicator
  public::imputer_distance,imputer_weights
  real(dp),parameter::qnan=transfer(int(z'7FF8000000000000',int64),0._dp)
  abstract interface
    function imputer_distance(x,y,missing_values)result(value)
      import dp
      real(dp),intent(in)::x(:),y(:),missing_values
      real(dp)::value
    end function
    function imputer_weights(distances)result(weights)
      import dp
      real(dp),intent(in)::distances(:,:)
      real(dp),allocatable::weights(:,:)
    end function
  end interface
  type :: missing_indicator
    character(16) :: features='missing-only'
    logical :: error_on_new=.true.
    real(dp)::missing_values=qnan
    integer :: n_features_in_=0
    integer, allocatable :: features_(:)
  contains
    procedure :: fit=>indicator_fit
    procedure :: transform=>indicator_transform
    procedure :: fit_transform=>indicator_fit_transform
  end type
  type :: knn_imputer
    integer :: n_neighbors=5,n_features_in_=0
    character(16) :: weights='uniform'
    character(16)::metric='nan_euclidean'
    real(dp)::missing_values=qnan
    procedure(imputer_distance),pointer,nopass::metric_function=>null()
    procedure(imputer_weights),pointer,nopass::weights_function=>null()
    logical :: keep_empty_features=.false.,add_indicator=.false.
    logical, allocatable :: valid_mask_(:)
    type(missing_indicator) :: indicator_
    real(dp), allocatable, private :: training_(:,:),means_(:)
    logical,allocatable,private::mask_fit_(:,:)
  contains
    procedure :: fit=>knn_imputer_fit
    procedure :: transform=>knn_imputer_transform
    procedure :: fit_transform=>knn_imputer_fit_transform
  end type
contains
  subroutine impute_check(x,marker)
    real(dp), intent(in) :: x(:,:)
    real(dp),intent(in)::marker
    call require(size(x,1)>0.and.size(x,2)>0,'imputation X must be nonempty')
    if(ieee_is_nan(marker))then
      call require(all(ieee_is_finite(x).or.ieee_is_nan(x)),'imputation X contains infinity')
    else
      call require(all(ieee_is_finite(x)),'non-NaN imputation marker requires finite X')
    end if
  end subroutine

  function missing_mask(x,marker)result(mask)
    real(dp),intent(in)::x(:,:),marker
    logical::mask(size(x,1),size(x,2))
    if(ieee_is_nan(marker))then
      mask=ieee_is_nan(x)
    else
      mask=x==marker
    end if
  end function

  recursive real(dp)function numpy_sum(x)result(total)
    ! NumPy's real64 fast-axis pairwise reduction (existing BSD notice).
    real(dp),intent(in)::x(:)
    real(dp)::part(8)
    integer::n,i,j,whole,split
    n=size(x);total=-0._dp
    if(n<8)then
      do i=1,n
        total=total+x(i)
      end do
    else if(n<=128)then
      part=x(:8);whole=n-mod(n,8)
      do i=9,whole,8
        do j=1,8
          part(j)=part(j)+x(i+j-1)
        end do
      end do
      total=((part(1)+part(2))+(part(3)+part(4)))+((part(5)+part(6))+(part(7)+part(8)))
      do i=whole+1,n
        total=total+x(i)
      end do
    else
      split=n/2;split=split-mod(split,8)
      total=numpy_sum(x(:split))+numpy_sum(x(split+1:))
    end if
    total=0._dp+total ! np.sum's reduction identity also fixes all-negative-zero sums.
  end function

  subroutine indicator_fit(self,x)
    class(missing_indicator), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    logical, allocatable :: missing(:)
    integer :: j
    call impute_check(x,self%missing_values)
    call require(self%features=='missing-only'.or.self%features=='all','unknown MissingIndicator features mode')
    self%n_features_in_=size(x,2); missing=any(missing_mask(x,self%missing_values),dim=1)
    if(self%features=='all') missing=.true.
    self%features_=pack([(j,j=1,size(x,2))],missing)
  end subroutine

  function indicator_transform(self,x) result(mask)
    class(missing_indicator), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    logical, allocatable :: mask(:,:),selected(:)
    integer :: j
    call require(allocated(self%features_),'MissingIndicator is not fitted')
    call impute_check(x,self%missing_values)
    call require(size(x,2)==self%n_features_in_,'MissingIndicator feature count mismatch')
    if(self%features=='missing-only'.and.self%error_on_new) then
      allocate(selected(size(x,2))); selected=.false.; selected(self%features_)=.true.
      do j=1,size(x,2)
        if(.not.selected(j)) call require(.not.any(missing_mask(x(:,j:j),self%missing_values)), &
          'MissingIndicator new missing feature')
      end do
    end if
    mask=missing_mask(x(:,self%features_),self%missing_values)
  end function

  function indicator_fit_transform(self,x) result(mask)
    class(missing_indicator), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    logical, allocatable :: mask(:,:)
    call self%fit(x); mask=self%transform(x)
  end function

  subroutine knn_imputer_fit(self,x)
    class(knn_imputer), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: j,n
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call impute_check(x,self%missing_values)
    call controls(self)
    self%training_=x; self%n_features_in_=size(x,2)
    self%mask_fit_=missing_mask(x,self%missing_values)
    self%valid_mask_=any(.not.self%mask_fit_,dim=1)
    self%means_=spread(0._dp,1,size(x,2))
    do j=1,size(x,2)
      n=count(.not.self%mask_fit_(:,j))
      if(n>0) self%means_(j)=numpy_sum(merge(0._dp,x(:,j),self%mask_fit_(:,j)))/n
    end do
    self%indicator_%features='missing-only'; self%indicator_%error_on_new=.false.
    self%indicator_%missing_values=self%missing_values
    call self%indicator_%fit(x)
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end subroutine

  subroutine controls(self)
    class(knn_imputer),intent(in)::self
    call require(self%n_neighbors>0,'KNNImputer n_neighbors must be positive')
    call require(any(self%weights==[character(16)::'uniform','distance','callable']),'unknown KNNImputer weights')
    call require(self%metric=='nan_euclidean'.or.self%metric=='callable','unknown KNNImputer metric')
    if(self%metric=='callable')call require(associated(self%metric_function),'KNNImputer metric procedure is missing')
    if(self%weights=='callable')call require(associated(self%weights_function),'KNNImputer weight procedure is missing')
  end subroutine

  function knn_imputer_transform(self,x,working_memory) result(z)
    class(knn_imputer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp),optional,intent(in)::working_memory
    real(dp), allocatable :: z(:,:),values(:,:),distances(:,:),donor_distances(:,:),w(:,:),products(:)
    logical, allocatable :: mask(:,:),indicators(:,:)
    integer, allocatable :: columns(:),rows(:),receivers(:),donors(:),order(:),chosen(:,:)
    real(dp)::memory,capacity,numerator,denominator,average
    logical::flags(size(ieee_all)),modes(size(ieee_all)),masked_division
    integer :: i,j,k,r,n,p,selected,width,first,last,chunk_rows,receiver
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%training_),'KNNImputer is not fitted')
    call impute_check(x,self%missing_values)
    call require(size(x,2)==self%n_features_in_,'KNNImputer feature count mismatch')
    call controls(self)
    n=size(self%training_,1);p=size(x,2);values=x;mask=missing_mask(x,self%missing_values)
    rows=pack([(i,i=1,size(x,1))],any(mask(:,pack([(j,j=1,p)],self%valid_mask_)),dim=2))
    memory=1024;if(present(working_memory))memory=working_memory
    call require(ieee_is_finite(memory).and.memory>=0,'KNNImputer working memory must be finite and nonnegative')
    chunk_rows=max(1,size(rows))
    capacity=memory*(1048576._dp/(8._dp*n))
    if(capacity<size(rows))chunk_rows=max(1,int(floor(capacity)))
    do first=1,size(rows),chunk_rows
      last=min(size(rows),first+chunk_rows-1)
      if(self%metric=='nan_euclidean')then
        distances=pairwise_distances(x(rows(first:last),:),self%training_,metric='nan_euclidean', &
          missing_values=self%missing_values)
      else
        allocate(distances(last-first+1,n))
        do i=first,last
          do r=1,n
            distances(i-first+1,r)=self%metric_function(x(rows(i),:),self%training_(r,:),self%missing_values)
          end do
        end do
      end if
      do j=1,p
        if(.not.self%valid_mask_(j)) cycle
        donors=pack([(r,r=1,n)],.not.self%mask_fit_(:,j))
        receivers=pack([(i,i=1,last-first+1)],mask(rows(first:last),j))
        do k=1,size(receivers)
          i=receivers(k)
          if(all(ieee_is_nan(distances(i,donors))))values(rows(first+i-1),j)=self%means_(j)
        end do
        receivers=pack(receivers,[(.not.all(ieee_is_nan(distances(receivers(k),donors))),k=1,size(receivers))])
        if(size(receivers)==0)cycle
        selected=min(self%n_neighbors,size(donors))
        allocate(chosen(size(receivers),selected),donor_distances(size(receivers),selected))
        do k=1,size(receivers)
          order=numpy_argpartition(distances(receivers(k),donors),selected)
          chosen(k,:)=donors(order(:selected))
          donor_distances(k,:)=distances(receivers(k),chosen(k,:))
        end do
        select case(self%weights)
        case('uniform');w=spread(spread(1._dp,1,size(receivers)),2,selected)
          ! Uniform weighting depends only on NaN distances, including infinity.
          w=1;where(ieee_is_nan(donor_distances))w=0
        case('distance')
          w=1._dp/donor_distances
          do k=1,size(receivers)
            if(any(.not.ieee_is_finite(w(k,:)).and..not.ieee_is_nan(w(k,:)))) &
              w(k,:)=merge(1._dp,0._dp,.not.ieee_is_finite(w(k,:)).and..not.ieee_is_nan(w(k,:)))
          end do
        case('callable')
          w=self%weights_function(donor_distances)
          call require(all(shape(w)==shape(donor_distances)),'KNNImputer weight procedure returned an invalid shape')
        end select
        where(ieee_is_nan(w))w=0
        do k=1,size(receivers)
          products=self%training_(chosen(k,:),j)*w(k,:)
          numerator=numpy_sum(products);denominator=numpy_sum(w(k,:));average=numerator/denominator
          ! np.ma.average(...).data retains the numerator at masked divisions.
          masked_division=.not.ieee_is_finite(average).or.abs(numerator)*tiny(1._dp)>=abs(denominator)
          if(masked_division)average=0
          average=average+merge(1._dp,0._dp,masked_division)*numerator
          receiver=rows(first+receivers(k)-1);values(receiver,j)=average
        end do
        deallocate(chosen,donor_distances)
      end do
      deallocate(distances)
    end do
    if(self%keep_empty_features) then
      columns=[(j,j=1,p)]
      do j=1,p
        if(.not.self%valid_mask_(j)) values(:,j)=0
      end do
    else
      columns=pack([(j,j=1,p)],self%valid_mask_)
    end if
    width=size(columns)
    if(self%add_indicator) then
      indicators=mask(:,self%indicator_%features_)
      allocate(z(size(x,1),width+size(indicators,2)))
      z(:,:width)=values(:,columns); z(:,width+1:)=merge(1._dp,0._dp,indicators)
    else
      z=values(:,columns)
    end if
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end function

  function knn_imputer_fit_transform(self,x,working_memory) result(z)
    class(knn_imputer), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp),optional,intent(in)::working_memory
    real(dp), allocatable :: z(:,:)
    call self%fit(x); z=self%transform(x,working_memory)
  end function
end module
