! Dense integer-label contracts from sklearn 1.6.1 preprocessing/_label.py.
! Adapted under BSD-3-Clause; see THIRD_PARTY_NOTICES.md and LICENSES/.
module sklearn_label_binarization
  use sklearn_common, only: dp,require,unique_labels,label_index
  use sklearn_sparse,only:csr_matrix
  use sklearn_label_binarize,only:label_binarize,label_binarize_csr
  use sklearn_numpy_ordering,only:numpy_argsort
  use sklearn_integer_sets,only:integer_set_order
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan
  implicit none
  private
  public :: label_binarizer,multi_label_binarizer,label_set
  ! A native representation of one sample's iterable of integer labels.
  ! Unallocated values represent an empty set; duplicates are permitted.
  type :: label_set
    integer, allocatable :: values(:)
  end type
  type :: label_binarizer
    integer :: neg_label=0,pos_label=1
    integer, allocatable :: classes_(:)
    character(24) :: y_type_=''
    logical :: sparse_input_=.false.
  contains
    procedure,private :: lb_fit,lb_fit_matrix,lb_fit_sparse
    generic :: fit=>lb_fit,lb_fit_matrix,lb_fit_sparse
    procedure,private :: lb_transform,lb_transform_matrix,lb_transform_sparse
    generic :: transform=>lb_transform,lb_transform_matrix,lb_transform_sparse
    procedure,private :: lb_fit_transform,lb_fit_transform_matrix,lb_fit_transform_sparse
    generic :: fit_transform=>lb_fit_transform,lb_fit_transform_matrix,lb_fit_transform_sparse
    procedure,private :: lb_transform_csr,lb_transform_matrix_csr,lb_transform_sparse_csr
    generic :: transform_csr=>lb_transform_csr,lb_transform_matrix_csr,lb_transform_sparse_csr
    procedure,private :: lb_fit_transform_csr,lb_fit_transform_matrix_csr,lb_fit_transform_sparse_csr
    generic :: fit_transform_csr=>lb_fit_transform_csr,lb_fit_transform_matrix_csr,lb_fit_transform_sparse_csr
    procedure,private :: lb_indicator_real,lb_indicator_integer,lb_indicator_long,lb_indicator_csr
    generic :: inverse_transform_indicator=>lb_indicator_real,lb_indicator_integer,lb_indicator_long,lb_indicator_csr
    procedure,private :: lb_indicator_sparse_real,lb_indicator_sparse_integer,lb_indicator_sparse_long,lb_indicator_sparse_csr
    generic :: inverse_transform_indicator_csr=>lb_indicator_sparse_real,lb_indicator_sparse_integer, &
      lb_indicator_sparse_long,lb_indicator_sparse_csr
    procedure, private :: lb_inverse_real,lb_inverse_integer
    generic :: inverse_transform=>lb_inverse_real,lb_inverse_integer
  end type
  type :: multi_label_binarizer
    integer, allocatable :: classes(:),classes_(:)
  contains
    procedure :: fit=>mlb_fit
    procedure :: transform=>mlb_transform
    procedure :: fit_transform=>mlb_fit_transform
    procedure :: transform_csr=>mlb_transform_csr
    procedure :: fit_transform_csr=>mlb_fit_transform_csr
    procedure, private :: mlb_inverse_real,mlb_inverse_integer
    procedure,private::mlb_inverse_csr
    generic :: inverse_transform=>mlb_inverse_real,mlb_inverse_integer,mlb_inverse_csr
  end type
contains
  subroutine lb_parameters(self)
    class(label_binarizer), intent(in) :: self
    call require(self%neg_label<self%pos_label,'LabelBinarizer neg_label must be less than pos_label')
  end subroutine
  subroutine lb_fit(self,y)
    class(label_binarizer), intent(inout) :: self
    integer, intent(in) :: y(:)
    call lb_parameters(self)
    call require(size(y)>0,'LabelBinarizer labels must be nonempty')
    self%classes_=unique_labels(y)
    self%y_type_='binary'
    if(size(self%classes_)>2) self%y_type_='multiclass'
    self%sparse_input_=.false.
  end subroutine
  function lb_transform(self,y) result(z)
    class(label_binarizer), intent(in) :: self
    integer, intent(in) :: y(:)
    integer, allocatable :: z(:,:),query_classes(:)
    integer :: c,width,i,j
    logical :: binary_query
    call require(allocated(self%classes_),'LabelBinarizer is not fitted')
    call lb_parameters(self)
    call require(size(y)>0,'LabelBinarizer labels must be nonempty')
    c=size(self%classes_)
    call require(c>0,'LabelBinarizer fitted classes must be nonempty')
    query_classes=unique_labels(y); binary_query=size(query_classes)<=2.and.c<=2
    width=c
    if(binary_query) width=1
    allocate(z(size(y),width)); z=self%neg_label
    do i=1,size(y)
      j=label_index(self%classes_,y(i))
      if(binary_query) then
        if(c==2.and.j==2) z(i,1)=self%pos_label
      else
        if(j>0) z(i,j)=self%pos_label
      end if
    end do
  end function
  function lb_fit_transform(self,y) result(z)
    class(label_binarizer), intent(inout) :: self
    integer, intent(in) :: y(:)
    integer, allocatable :: z(:,:)
    call self%fit(y); z=self%transform(y)
  end function
  logical function lb_is_indicator(y) result(indicator)
    integer,intent(in)::y(:,:)
    integer::i,j,first,second
    logical::found
    indicator=.false.
    if(size(y,2)<=1.or.size(y,1)==0) return
    first=y(1,1);second=first;found=.false.
    do j=1,size(y,2)
      do i=1,size(y,1)
        if(y(i,j)==first) cycle
        if(.not.found) then
          second=y(i,j);found=.true.
        else if(y(i,j)/=second) then
          return
        end if
      end do
    end do
    indicator=.true.
  end function
  subroutine lb_fit_matrix(self,y)
    class(label_binarizer),intent(inout)::self
    integer,intent(in)::y(:,:)
    integer::j
    call lb_parameters(self)
    call require(size(y,1)>0.and.size(y,2)>0,'LabelBinarizer labels must be nonempty')
    if(size(y,2)==1) then
      call lb_fit(self,y(:,1));return
    end if
    call require(lb_is_indicator(y),'LabelBinarizer multioutput targets are unsupported')
    self%classes_=[(j-1,j=1,size(y,2))]
    self%y_type_='multilabel-indicator'
    self%sparse_input_=.false.
  end subroutine
  logical function lb_sparse_indicator(y) result(indicator)
    type(csr_matrix),intent(in)::y
    real(dp)::first,second
    integer::i
    logical::found,zero
    call y%validate()
    indicator=.false.
    if(y%n_cols<=1) return
    if(size(y%data)==0) then
      indicator=.true.;return
    end if
    first=y%data(1);second=first;found=.false.;zero=.false.
    do i=1,size(y%data)
      if(.not.ieee_is_finite(y%data(i))) return
      if(y%data(i)<-2._dp**63.or.y%data(i)>=2._dp**63) return
      if(y%data(i)/=real(int(y%data(i),int64),dp)) return
      if(y%data(i)==0) zero=.true.
      if(y%data(i)==first) cycle
      if(.not.found) then
        second=y%data(i);found=.true.
      else if(y%data(i)/=second) then
        return
      end if
    end do
    ! Sparse target classification examines stored values, including explicit
    ! zeros/duplicates; implicit zeros do not enter this distinct-value test.
    indicator=.not.found.or.zero
  end function
  subroutine lb_fit_sparse(self,y)
    class(label_binarizer),intent(inout)::self
    type(csr_matrix),intent(in)::y
    integer::j
    call lb_parameters(self)
    call y%validate()
    call require(y%n_rows>0.and.y%n_cols>0,'LabelBinarizer labels must be nonempty')
    call require(lb_sparse_indicator(y),'LabelBinarizer sparse fitting requires indicator targets')
    self%classes_=[(j-1,j=1,y%n_cols)]
    self%y_type_='multilabel-indicator';self%sparse_input_=.true.
  end subroutine
  subroutine lb_check_sparse(self,y)
    class(label_binarizer),intent(in)::self
    type(csr_matrix),intent(in)::y
    call require(allocated(self%classes_),'LabelBinarizer is not fitted')
    call require(.not.lb_sparse_indicator(y).or.self%y_type_=='multilabel-indicator', &
      'LabelBinarizer was not fitted with multilabel input')
  end subroutine
  function lb_transform_sparse(self,y) result(z)
    class(label_binarizer),intent(in)::self
    type(csr_matrix),intent(in)::y
    integer(int64),allocatable::z(:,:)
    call lb_check_sparse(self,y)
    z=label_binarize(y,self%classes_,self%neg_label,self%pos_label)
  end function
  function lb_transform_sparse_csr(self,y) result(z)
    class(label_binarizer),intent(in)::self
    type(csr_matrix),intent(in)::y
    type(csr_matrix)::z
    call lb_check_sparse(self,y)
    z=label_binarize_csr(y,self%classes_,self%neg_label,self%pos_label)
  end function
  function lb_fit_transform_sparse(self,y) result(z)
    class(label_binarizer),intent(inout)::self
    type(csr_matrix),intent(in)::y
    integer(int64),allocatable::z(:,:)
    call self%fit(y);z=self%transform(y)
  end function
  function lb_fit_transform_sparse_csr(self,y) result(z)
    class(label_binarizer),intent(inout)::self
    type(csr_matrix),intent(in)::y
    type(csr_matrix)::z
    call self%fit(y);z=self%transform_csr(y)
  end function
  subroutine lb_check_matrix(self,y)
    class(label_binarizer),intent(in)::self
    integer,intent(in)::y(:,:)
    call require(allocated(self%classes_),'LabelBinarizer is not fitted')
    call require(.not.lb_is_indicator(y).or.self%y_type_=='multilabel-indicator', &
      'LabelBinarizer was not fitted with multilabel input')
  end subroutine
  function lb_transform_matrix(self,y) result(z)
    class(label_binarizer),intent(in)::self
    integer,intent(in)::y(:,:)
    integer,allocatable::z(:,:)
    call lb_check_matrix(self,y)
    z=label_binarize(y,self%classes_,self%neg_label,self%pos_label)
  end function
  function lb_fit_transform_matrix(self,y) result(z)
    class(label_binarizer),intent(inout)::self
    integer,intent(in)::y(:,:)
    integer,allocatable::z(:,:)
    call self%fit(y);z=self%transform(y)
  end function
  function lb_transform_csr(self,y) result(z)
    class(label_binarizer),intent(in)::self
    integer,intent(in)::y(:)
    type(csr_matrix)::z
    call require(allocated(self%classes_),'LabelBinarizer is not fitted')
    z=label_binarize_csr(y,self%classes_,self%neg_label,self%pos_label)
  end function
  function lb_transform_matrix_csr(self,y) result(z)
    class(label_binarizer),intent(in)::self
    integer,intent(in)::y(:,:)
    type(csr_matrix)::z
    call lb_check_matrix(self,y)
    z=label_binarize_csr(y,self%classes_,self%neg_label,self%pos_label)
  end function
  function lb_fit_transform_csr(self,y) result(z)
    class(label_binarizer),intent(inout)::self
    integer,intent(in)::y(:)
    type(csr_matrix)::z
    call self%fit(y);z=self%transform_csr(y)
  end function
  function lb_fit_transform_matrix_csr(self,y) result(z)
    class(label_binarizer),intent(inout)::self
    integer,intent(in)::y(:,:)
    type(csr_matrix)::z
    call self%fit(y);z=self%transform_csr(y)
  end function
  subroutine lb_indicator_parameters(self,width,threshold,cut)
    class(label_binarizer),intent(in)::self
    integer,intent(in)::width
    real(dp),optional,intent(in)::threshold
    real(dp),intent(out)::cut
    call require(allocated(self%classes_),'LabelBinarizer is not fitted')
    call require(self%y_type_=='multilabel-indicator','LabelBinarizer inverse indicator needs a multilabel fit')
    call require(width==size(self%classes_),'LabelBinarizer inverse indicator class count mismatch')
    cut=.5_dp*real(self%pos_label,dp)+.5_dp*real(self%neg_label,dp)
    if(present(threshold)) cut=threshold
  end subroutine
  impure elemental logical function lb_above(value,cut) result(above)
    real(dp),intent(in)::value,cut
    real(dp),volatile::left,right
    ! Volatile scalar operands prevent speculative SIMD ordered comparisons:
    ! even IEEE_QUIET_GT is lowered to a signaling SSE predicate by GCC 15 -O3.
    left=value;right=cut;above=.false.
    if(ieee_is_nan(left).or.ieee_is_nan(right)) return
    above=left>right
  end function
  function lb_indicator_real(self,z,threshold) result(y)
    class(label_binarizer),intent(in)::self
    real(dp),intent(in)::z(:,:)
    real(dp),optional,intent(in)::threshold
    integer,allocatable::y(:,:)
    real(dp)::cut
    call lb_indicator_parameters(self,size(z,2),threshold,cut)
    y=merge(1,0,lb_above(z,cut))
  end function
  function lb_indicator_integer(self,z,threshold) result(y)
    class(label_binarizer),intent(in)::self
    integer,intent(in)::z(:,:)
    real(dp),optional,intent(in)::threshold
    integer,allocatable::y(:,:)
    y=lb_indicator_real(self,real(z,dp),threshold)
  end function
  function lb_indicator_long(self,z,threshold) result(y)
    class(label_binarizer),intent(in)::self
    integer(int64),intent(in)::z(:,:)
    real(dp),optional,intent(in)::threshold
    integer,allocatable::y(:,:)
    y=lb_indicator_real(self,real(z,dp),threshold)
  end function
  function lb_indicator_sparse_csr(self,z,threshold) result(y)
    class(label_binarizer),intent(in)::self
    type(csr_matrix),intent(in)::z
    real(dp),optional,intent(in)::threshold
    type(csr_matrix)::y
    real(dp)::cut
    integer::i,k,next,total
    call z%validate()
    call lb_indicator_parameters(self,z%n_cols,threshold,cut)
    ! At a nonpositive cut implicit zero entries can become positive.
    ! NaN is unordered, so neither stored nor implicit entries pass it.
    if(.not.lb_above(cut,0._dp)) then
      y=lb_indicator_sparse_real(self,z%to_dense(),cut);return
    end if
    total=count(lb_above(z%data,cut))
    y%n_rows=z%n_rows;y%n_cols=z%n_cols
    allocate(y%indptr(z%n_rows+1),y%indices(total),y%data(total));next=1
    do i=1,z%n_rows
      y%indptr(i)=next
      do k=z%indptr(i),z%indptr(i+1)-1
        if(.not.lb_above(z%data(k),cut)) cycle
        y%indices(next)=z%indices(k);y%data(next)=1._dp;next=next+1
      end do
    end do
    y%indptr(z%n_rows+1)=next
  end function
  function lb_indicator_csr(self,z,threshold) result(y)
    class(label_binarizer),intent(in)::self
    type(csr_matrix),intent(in)::z
    real(dp),optional,intent(in)::threshold
    integer,allocatable::y(:,:)
    type(csr_matrix)::encoded
    encoded=lb_indicator_sparse_csr(self,z,threshold)
    y=int(encoded%to_dense())
  end function
  function lb_indicator_sparse_real(self,z,threshold) result(y)
    class(label_binarizer),intent(in)::self
    real(dp),intent(in)::z(:,:)
    real(dp),optional,intent(in)::threshold
    type(csr_matrix)::y
    integer::i,j,next,total
    real(dp)::cut
    call lb_indicator_parameters(self,size(z,2),threshold,cut)
    total=count(lb_above(z,cut));y%n_rows=size(z,1);y%n_cols=size(z,2)
    allocate(y%indptr(y%n_rows+1),y%indices(total),y%data(total));next=1
    do i=1,y%n_rows
      y%indptr(i)=next
      do j=1,y%n_cols
        if(.not.lb_above(z(i,j),cut)) cycle
        y%indices(next)=j;y%data(next)=1._dp;next=next+1
      end do
    end do
    y%indptr(y%n_rows+1)=next
  end function
  function lb_indicator_sparse_integer(self,z,threshold) result(y)
    class(label_binarizer),intent(in)::self
    integer,intent(in)::z(:,:)
    real(dp),optional,intent(in)::threshold
    type(csr_matrix)::y
    y=lb_indicator_sparse_real(self,real(z,dp),threshold)
  end function
  function lb_indicator_sparse_long(self,z,threshold) result(y)
    class(label_binarizer),intent(in)::self
    integer(int64),intent(in)::z(:,:)
    real(dp),optional,intent(in)::threshold
    type(csr_matrix)::y
    y=lb_indicator_sparse_real(self,real(z,dp),threshold)
  end function
  function lb_inverse_real(self,z,threshold) result(y)
    class(label_binarizer), intent(in) :: self
    real(dp), intent(in) :: z(:,:)
    real(dp), intent(in), optional :: threshold
    integer, allocatable :: y(:)
    real(dp) :: cut
    integer :: c,i,j,column
    call require(allocated(self%classes_),'LabelBinarizer is not fitted')
    call require(self%y_type_/='multilabel-indicator','LabelBinarizer use inverse_transform_indicator for a multilabel fit')
    c=size(self%classes_)
    call require(c>0,'LabelBinarizer fitted classes must be nonempty')
    call require(size(z,2)>0,'LabelBinarizer inverse needs at least one column')
    call require(all(ieee_is_finite(z)),'LabelBinarizer inverse scores must be finite')
    allocate(y(size(z,1)))
    if(trim(self%y_type_)=='multiclass') then
      do i=1,size(z,1)
        ! Source classes.take(...,mode="clip") also accepts a changed score width.
        j=min(maxloc(z(i,:),dim=1),c); y(i)=self%classes_(j)
      end do
    else
      call require(size(z,2)<=2,'LabelBinarizer binary inverse needs one or two columns')
      cut=.5_dp*real(self%pos_label,dp)+.5_dp*real(self%neg_label,dp)
      if(present(threshold)) cut=threshold
      call require(ieee_is_finite(cut),'LabelBinarizer inverse threshold must be finite')
      column=size(z,2)
      if(c==1.and.column==2) then
        call require(.not.any(z(:,2)>cut),'LabelBinarizer single-class inverse selected missing positive class')
      end if
      y=self%classes_(1)
      if(c==2) then
        do i=1,size(z,1)
          if(z(i,column)>cut) y(i)=self%classes_(2)
        end do
      end if
    end if
  end function
  function lb_inverse_integer(self,z,threshold) result(y)
    class(label_binarizer), intent(in) :: self
    integer, intent(in) :: z(:,:)
    real(dp), intent(in), optional :: threshold
    integer, allocatable :: y(:)
    y=lb_inverse_real(self,real(z,dp),threshold)
  end function
  subroutine mlb_fit(self,y)
    class(multi_label_binarizer), intent(inout) :: self
    type(label_set), intent(in) :: y(:)
    integer, allocatable :: flat(:),distinct(:)
    integer :: i,n
    integer(int64) :: total,first
    if(allocated(self%classes)) then
      if(size(self%classes)>0) then
        distinct=sorted_unique(self%classes)
        call require(size(distinct)==size(self%classes),'MultiLabelBinarizer classes contain duplicates')
      end if
      self%classes_=self%classes
    else
      total=0
      do i=1,size(y)
        if(allocated(y(i)%values)) total=total+int(size(y(i)%values),int64)
      end do
      call require(total<=huge(n),'MultiLabelBinarizer label count overflow')
      allocate(flat(int(total))); first=1
      do i=1,size(y)
        if(.not.allocated(y(i)%values)) cycle
        n=size(y(i)%values); flat(first:first+n-1)=y(i)%values; first=first+n
      end do
      if(total>0) then
        self%classes_=sorted_unique(flat)
      else
        self%classes_=[integer ::]
      end if
    end if
  end subroutine
  function mlb_transform(self,y) result(z)
    class(multi_label_binarizer), intent(in) :: self
    type(label_set), intent(in) :: y(:)
    integer, allocatable :: z(:,:)
    integer :: i,j,column
    call require(allocated(self%classes_),'MultiLabelBinarizer is not fitted')
    allocate(z(size(y),size(self%classes_))); z=0
    do i=1,size(y)
      if(.not.allocated(y(i)%values)) cycle
      do j=1,size(y(i)%values)
        column=label_index(self%classes_,y(i)%values(j))
        ! Source ignores unknown labels (and emits a Python warning).
        if(column>0) z(i,column)=1
      end do
    end do
  end function
  function mlb_fit_transform(self,y) result(z)
    class(multi_label_binarizer), intent(inout) :: self
    type(label_set), intent(in) :: y(:)
    integer, allocatable :: z(:,:)
    call self%fit(y); z=self%transform(y)
  end function
  function mlb_inverse_real(self,z) result(y)
    class(multi_label_binarizer), intent(in) :: self
    real(dp), intent(in) :: z(:,:)
    type(label_set), allocatable :: y(:)
    integer :: i
    call require(allocated(self%classes_),'MultiLabelBinarizer is not fitted')
    call require(size(z,2)==size(self%classes_),'MultiLabelBinarizer inverse class count mismatch')
    call require(all(ieee_is_finite(z)),'MultiLabelBinarizer indicators must be finite')
    call require(all(z==0.or.z==1),'MultiLabelBinarizer indicators must be zero or one')
    allocate(y(size(z,1)))
    do i=1,size(z,1)
      y(i)%values=pack(self%classes_,z(i,:)==1)
    end do
  end function
  function mlb_inverse_integer(self,z) result(y)
    class(multi_label_binarizer), intent(in) :: self
    integer, intent(in) :: z(:,:)
    type(label_set), allocatable :: y(:)
    y=mlb_inverse_real(self,real(z,dp))
  end function
  function sorted_unique(labels) result(classes)
    integer,intent(in)::labels(:)
    integer,allocatable::classes(:),order(:),work(:)
    integer::i,n
    order=numpy_argsort(real(labels,dp));allocate(work(size(labels)));n=0
    do i=1,size(order)
      if(i>1) then
        if(labels(order(i))==labels(order(i-1))) cycle
      end if
      n=n+1;work(n)=labels(order(i))
    end do
    classes=work(:n)
  end function
  integer function mapped_column(sorted,order,label) result(column)
    integer,intent(in)::sorted(:),order(:),label
    integer::left,right,middle
    column=0;left=1;right=size(sorted)
    do while(left<=right)
      middle=left+(right-left)/2
      if(sorted(middle)==label) then
        column=order(middle);return
      else if(sorted(middle)<label) then
        left=middle+1
      else
        right=middle-1
      end if
    end do
  end function
  function sparse_map(self,y,discover) result(z)
    class(multi_label_binarizer),intent(in)::self
    type(label_set),intent(in)::y(:)
    logical,intent(in)::discover
    type(csr_matrix)::z
    integer,allocatable::order(:),sorted(:),work(:),row(:),keys(:),encounter(:),reverse(:)
    integer::i,j,n,column,seen,pos
    integer(int64)::total
    call require(allocated(self%classes_),'MultiLabelBinarizer is not fitted')
    order=numpy_argsort(real(self%classes_,dp));sorted=self%classes_(order)
    total=0
    do i=1,size(y)
      if(allocated(y(i)%values)) total=total+int(size(y(i)%values),int64)
    end do
    call require(total<huge(1),'MultiLabelBinarizer sparse stored count overflow')
    allocate(work(int(total)),encounter(size(sorted)),reverse(size(sorted)));encounter=0;seen=0;pos=1
    z%n_rows=size(y);z%n_cols=size(sorted);allocate(z%indptr(size(y)+1))
    do i=1,size(y)
      z%indptr(i)=pos;n=0
      if(allocated(y(i)%values)) then
        allocate(row(size(y(i)%values)))
        do j=1,size(y(i)%values)
          column=mapped_column(sorted,order,y(i)%values(j))
          if(column==0) cycle
          n=n+1
          if(discover) then
            if(encounter(column)==0) then
              seen=seen+1;encounter(column)=seen;reverse(seen)=column
            end if
            row(n)=encounter(column)-1
          else
            row(n)=column-1
          end if
        end do
        keys=integer_set_order(row(:n));deallocate(row)
        if(discover) then
          work(pos:pos+size(keys)-1)=reverse(keys+1)
        else
          work(pos:pos+size(keys)-1)=keys+1
        end if
        pos=pos+size(keys)
      end if
    end do
    z%indptr(size(y)+1)=pos;z%indices=work(:pos-1);allocate(z%data(pos-1));z%data=1
    call z%validate()
  end function
  function mlb_transform_csr(self,y) result(z)
    class(multi_label_binarizer),intent(in)::self
    type(label_set),intent(in)::y(:)
    type(csr_matrix)::z
    z=sparse_map(self,y,.false.)
  end function
  function mlb_fit_transform_csr(self,y) result(z)
    class(multi_label_binarizer),intent(inout)::self
    type(label_set),intent(in)::y(:)
    type(csr_matrix)::z
    call self%fit(y);z=sparse_map(self,y,.not.allocated(self%classes))
  end function
  function mlb_inverse_csr(self,z) result(y)
    class(multi_label_binarizer),intent(in)::self
    type(csr_matrix),intent(in)::z
    type(label_set),allocatable::y(:)
    integer::i
    call require(allocated(self%classes_),'MultiLabelBinarizer is not fitted')
    call z%validate()
    call require(z%n_cols==size(self%classes_),'MultiLabelBinarizer inverse class count mismatch')
    call require(all(ieee_is_finite(z%data)),'MultiLabelBinarizer indicators must be finite')
    call require(all(z%data==0.or.z%data==1),'MultiLabelBinarizer indicators must be zero or one')
    allocate(y(z%n_rows))
    do i=1,z%n_rows
      ! Source sparse inverse includes stored zeros and duplicate indices.
      y(i)%values=self%classes_(z%indices(z%indptr(i):z%indptr(i+1)-1))
    end do
  end function
end module
