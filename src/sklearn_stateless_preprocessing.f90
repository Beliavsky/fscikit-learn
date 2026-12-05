! sklearn 1.6.1 preprocessing/_data.py Normalizer, Binarizer and free functions.
! CSR semantics also follow sklearn utils/sparsefuncs*. BSD attribution:
! THIRD_PARTY_NOTICES.md. Original typed adapters are MIT contributions.
module sklearn_stateless_preprocessing
  use, intrinsic :: iso_fortran_env,only:int64
  use, intrinsic :: ieee_exceptions
  use sklearn_common, only: dp,require,check_x
  use sklearn_sparse, only: csr_matrix
  use sklearn_csc, only: csc_matrix,csr_from_csc
  use sklearn_libsvm_sparse,only:svm_sorted
  use sklearn_feature_extraction, only: feature_string
  use sklearn_transformer_protocol, only: dense_transformer
  use sklearn_ieee_math, only: ieee_difference,ieee_product,ieee_quotient
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan
  implicit none
  private
  public :: normalizer,binarizer,normalize,binarize,binarize_inplace,add_dummy_feature,normalize_columns
  public :: sorted_sparse ! Internal shared CSR helper; not re-exported by facade.
  interface add_dummy_feature
    module procedure dummy_dense,dummy_sparse,dummy_csc
  end interface
  interface normalize
    module procedure normalize_dense,normalize_sparse,normalize_csc
  end interface
  interface binarize
    module procedure binarize_dense,binarize_sparse,binarize_csc
  end interface
  type, abstract, extends(dense_transformer) :: stateless_transformer
    integer :: n_features_in_=0
    type(feature_string), allocatable :: feature_names_in_(:)
  contains
    procedure :: is_fitted=>bridge_fitted
    procedure :: bridge_features=>bridge_features
    procedure :: feature_names=>stateless_names
    procedure :: get_feature_names_out=>stateless_names
  end type
  type, extends(stateless_transformer) :: normalizer
    character(8) :: norm='l2'
  contains
    procedure :: fit_data=>normalizer_fit
    procedure, private :: fit_sparse=>normalizer_fit_sparse
    procedure,private :: fit_csc=>normalizer_fit_csc
    generic :: fit=>fit_data,fit_sparse,fit_csc
    procedure :: map_data=>normalizer_transform
    procedure, private :: transform_sparse=>normalizer_transform_sparse
    procedure,private :: transform_csc=>normalizer_transform_csc
    generic :: transform=>map_data,transform_sparse,transform_csc
    procedure, private :: fit_transform_dense=>normalizer_fit_transform,fit_transform_sparse=>normalizer_fit_transform_sparse
    procedure,private :: fit_transform_csc=>normalizer_fit_transform_csc
    generic :: fit_transform=>fit_transform_dense,fit_transform_sparse,fit_transform_csc
  end type
  type, extends(stateless_transformer) :: binarizer
    real(dp) :: threshold=0
  contains
    procedure :: fit_data=>binarizer_fit
    procedure, private :: fit_sparse=>binarizer_fit_sparse
    procedure,private :: fit_csc=>binarizer_fit_csc
    generic :: fit=>fit_data,fit_sparse,fit_csc
    procedure :: map_data=>binarizer_transform
    procedure, private :: transform_sparse=>binarizer_transform_sparse
    procedure,private :: transform_csc=>binarizer_transform_csc
    generic :: transform=>map_data,transform_sparse,transform_csc
    procedure, private :: fit_transform_dense=>binarizer_fit_transform,fit_transform_sparse=>binarizer_fit_transform_sparse
    procedure,private :: fit_transform_csc=>binarizer_fit_transform_csc
    generic :: fit_transform=>fit_transform_dense,fit_transform_sparse,fit_transform_csc
  end type
contains
  function normalize_owned_rows(x,norm,norms)result(z)
    type(csr_matrix),intent(in)::x
    character(*),optional,intent(in)::norm
    real(dp),allocatable,optional,intent(out)::norms(:)
    type(csr_matrix)::z
    real(dp),allocatable::scales(:)
    character(:),allocatable::kind
    integer::i,k,first,last,dest,start
    kind='l2';if(present(norm))kind=norm
    if(kind/='max')then
      z=normalize_sparse(x,norm,1,norms);return
    end if
    call sparse_data(x);z=svm_sorted(x);dest=1
    ! Source max reductions sort/coalesce first, including its std::sort tie order.
    do i=1,z%n_rows
      first=z%indptr(i);last=z%indptr(i+1)-1;z%indptr(i)=dest;start=dest
      do k=first,last
        if(dest>start)then
          if(z%indices(dest-1)==z%indices(k))then
            z%data(dest-1)=ieee_difference(z%data(dest-1),-z%data(k));cycle
          end if
        end if
        z%indices(dest)=z%indices(k);z%data(dest)=z%data(k);dest=dest+1
      end do
    end do
    z%indptr(z%n_rows+1)=dest;z%indices=z%indices(:dest-1);z%data=z%data(:dest-1)
    allocate(scales(z%n_rows));scales=0
    do i=1,z%n_rows
      do k=z%indptr(i),z%indptr(i+1)-1
        if(ieee_is_nan(z%data(k)))then
          scales(i)=z%data(k)
        else if(.not.ieee_is_nan(scales(i)))then
          scales(i)=max(scales(i),abs(z%data(k)))
        end if
      end do
      if(ieee_is_nan(scales(i)).or.scales(i)/=0)then
        do k=z%indptr(i),z%indptr(i+1)-1
          z%data(k)=ieee_quotient(z%data(k),scales(i))
        end do
      end if
    end do
    if(present(norms))norms=scales
  end function
  function normalize_columns(x,norm,norms)result(z)
    type(csc_matrix),intent(in)::x
    character(*),optional,intent(in)::norm
    real(dp),allocatable,optional,intent(out)::norms(:)
    type(csc_matrix)::z
    type(csr_matrix)::columns,scaled
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    z=csc_owned_prefix(x)
    columns%n_rows=z%n_cols;columns%n_cols=z%n_rows
    columns%indptr=z%indptr;columns%indices=z%indices;columns%data=z%data
    scaled=normalize_owned_rows(columns,norm,norms)
    z%indptr=scaled%indptr;z%indices=scaled%indices;z%data=scaled%data
    call ieee_set_status(status)
  end function
  function normalize_csc(x,norm,axis,norms)result(z)
    type(csc_matrix),intent(in)::x
    character(*),optional,intent(in)::norm
    integer,optional,intent(in)::axis
    real(dp),allocatable,optional,intent(out)::norms(:)
    type(csr_matrix)::z,rows
    type(csc_matrix)::columns
    type(ieee_status_type)::status
    integer::along
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    along=1;if(present(axis))along=axis
    call require(along==0.or.along==1,'normalization axis must be zero or one')
    if(along==1)then
      rows=csr_from_csc(x);z=normalize_owned_rows(rows,norm,norms)
    else
      columns=normalize_columns(x,norm,norms);z=csr_from_csc(columns)
    end if
    call ieee_set_status(status)
  end function
  subroutine normalizer_fit_csc(self,x,feature_names)
    class(normalizer),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::rows
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    rows=csr_from_csc(x);call self%fit_sparse(rows,feature_names)
    call ieee_set_status(status)
  end subroutine
  function normalizer_transform_csc(self,x)result(z)
    class(normalizer),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::z
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call query_width(self,x%n_cols);z=normalize_csc(x,self%norm)
    call ieee_set_status(status)
  end function
  function normalizer_fit_transform_csc(self,x,feature_names)result(z)
    class(normalizer),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call self%fit(x,feature_names);z=self%transform(x)
    call ieee_set_status(status)
  end function
  subroutine csc_data(x)
    type(csc_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'X must be nonempty')
    call require(all(ieee_is_finite(x%data)),'X contains NaN or infinity')
  end subroutine
  function csc_owned_prefix(x)result(z)
    type(csc_matrix),intent(in)::x
    type(csc_matrix)::z
    call x%validate();z=x
    z%indices=x%indices(:x%nnz());z%data=x%data(:x%nnz())
  end function
  subroutine binarize_inplace(x,threshold)
    type(csc_matrix),intent(inout)::x
    real(dp),optional,intent(in)::threshold
    real(dp)::t
    type(ieee_status_type)::status
    integer::j,k,first,last,dest
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call csc_data(x);t=0;if(present(threshold))t=threshold
    call require(ieee_is_finite(t),'binarization threshold must be finite')
    call require(t>=0,'cannot binarize a sparse matrix with threshold below zero')
    dest=1
    do j=1,x%n_cols
      first=x%indptr(j);last=x%indptr(j+1)-1;x%indptr(j)=dest
      do k=first,last
        if(x%data(k)<=t)cycle
        x%indices(dest)=x%indices(k);x%data(dest)=1;dest=dest+1
      end do
    end do
    x%indptr(x%n_cols+1)=dest;x%indices=x%indices(:dest-1);x%data=x%data(:dest-1)
    call ieee_set_status(status)
  end subroutine
  function binarize_csc(x,threshold)result(z)
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::threshold
    type(csc_matrix)::z
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    z=csc_owned_prefix(x);call binarize_inplace(z,threshold)
    call ieee_set_status(status)
  end function
  subroutine binarizer_fit_csc(self,x,feature_names)
    class(binarizer),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::rows
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    ! Source fit accepts CSR, converting and pruning CSC before finite checking.
    rows=csr_from_csc(x);call sparse_data(rows);call record_metadata(self,x%n_cols,feature_names)
    call ieee_set_status(status)
  end subroutine
  function binarizer_transform_csc(self,x)result(z)
    class(binarizer),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csc_matrix)::z
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call query_width(self,x%n_cols);z=binarize(x,self%threshold)
    call ieee_set_status(status)
  end function
  function binarizer_fit_transform_csc(self,x,feature_names)result(z)
    class(binarizer),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csc_matrix)::z
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call self%fit(x,feature_names);z=self%transform(x)
    call ieee_set_status(status)
  end function
  function dummy_csc(x,value)result(z)
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::value
    type(csc_matrix)::z
    type(ieee_status_type)::status
    real(dp)::amount
    integer::i,n,active
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call csc_data(x);amount=1;if(present(value))amount=value
    call require(ieee_is_finite(amount),'dummy feature value must be finite')
    call require(x%n_cols<huge(1)-1,'dummy feature count exceeds index capacity')
    active=x%nnz();call require(int(active,int64)+int(x%n_rows,int64)<int(huge(1),int64), &
      'dummy feature storage exceeds index capacity')
    n=active+x%n_rows;z%n_rows=x%n_rows;z%n_cols=x%n_cols+1
    allocate(z%indptr(z%n_cols+1),z%indices(n),z%data(n))
    z%indptr(1)=1;z%indptr(2:)=x%indptr+x%n_rows
    z%indices(:x%n_rows)=[(i,i=1,x%n_rows)];z%data(:x%n_rows)=amount
    z%indices(x%n_rows+1:)=x%indices(:active);z%data(x%n_rows+1:)=x%data(:active)
    call ieee_set_status(status)
  end function
  function dummy_dense(x,value)result(z)
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::value
    real(dp),allocatable::z(:,:)
    real(dp)::amount
    call check_x(x);amount=1;if(present(value))amount=value
    call require(ieee_is_finite(amount),'dummy feature value must be finite')
    call require(size(x,2)<huge(1),'dummy feature count exceeds index capacity')
    allocate(z(size(x,1),size(x,2)+1));z(:,1)=amount;z(:,2:)=x
  end function
  ! Original index introsort with the pinned SciPy/libstdc++ partition order.
  ! Sorting duplicate column indices is observable in floating-point coalescing.
  subroutine dummy_swap(ids,i,j)
    integer,intent(inout)::ids(0:)
    integer,intent(in)::i,j
    integer::t
    t=ids(i);ids(i)=ids(j);ids(j)=t
  end subroutine
  subroutine dummy_heap(keys,ids,first,last)
    integer,intent(in)::keys(:),first,last
    integer,intent(inout)::ids(0:)
    integer::n,i,tail,hole,child,parent,value,top,bottom
    n=last-first
    do i=n/2-1,0,-1
      hole=i;value=ids(first+hole);bottom=n;call adjust()
    end do
    do tail=n-1,1,-1
      value=ids(first+tail);ids(first+tail)=ids(first);hole=0;bottom=tail;call adjust()
    end do
  contains
    subroutine adjust()
      top=hole;child=2*hole+2
      do while(child<bottom)
        if(keys(ids(first+child))<keys(ids(first+child-1)))child=child-1
        ids(first+hole)=ids(first+child);hole=child;child=2*hole+2
      end do
      if(child==bottom)then
        ids(first+hole)=ids(first+child-1);hole=child-1
      end if
      do while(hole>top)
        parent=(hole-1)/2
        if(keys(ids(first+parent))>=keys(value))exit
        ids(first+hole)=ids(first+parent);hole=parent
      end do
      ids(first+hole)=value
    end subroutine
  end subroutine
  recursive subroutine dummy_sort(keys,ids,begin,finish,depth)
    integer,intent(in)::keys(:),begin,finish,depth
    integer,intent(inout)::ids(0:)
    integer::first,last,level,a,b,c,chosen,pivot,i,j,cut
    first=begin;last=finish;level=depth
    do while(last-first>16)
      if(level==0)then
        call dummy_heap(keys,ids,first,last);return
      end if
      level=level-1;a=first+1;b=(first+last)/2;c=last-1
      if(keys(ids(a))<keys(ids(b)))then
        if(keys(ids(b))<keys(ids(c)))then
          chosen=b
        else if(keys(ids(a))<keys(ids(c)))then
          chosen=c
        else
          chosen=a
        end if
      else if(keys(ids(a))<keys(ids(c)))then
        chosen=a
      else if(keys(ids(b))<keys(ids(c)))then
        chosen=c
      else
        chosen=b
      end if
      call dummy_swap(ids,first,chosen);pivot=keys(ids(first));i=first+1;j=last
      do
        do while(i<last)
          if(keys(ids(i))>=pivot)exit
          i=i+1
        end do
        j=j-1
        do while(j>first)
          if(keys(ids(j))<=pivot)exit
          j=j-1
        end do
        if(i>=j)exit
        call dummy_swap(ids,i,j);i=i+1
      end do
      cut=i;call dummy_sort(keys,ids,cut,last,level);last=cut
    end do
  end subroutine
  function dummy_column_order(keys)result(ids)
    integer,intent(in)::keys(:)
    integer::ids(size(keys)),n,i,j,value,depth
    n=size(keys);ids=[(i,i=1,n)];if(n<=1)return
    depth=2*int(log(real(n,dp))/log(2._dp));call dummy_sort(keys,ids,0,n,depth)
    do i=2,n
      value=ids(i);j=i
      do while(j>1)
        if(keys(ids(j-1))<=keys(value))exit
        ids(j)=ids(j-1);j=j-1
      end do
      ids(j)=value
    end do
  end function
  function dummy_sparse(x,value)result(z)
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::value
    type(csr_matrix)::z
    real(dp)::amount
    real(dp),allocatable::data(:)
    integer,allocatable::columns(:),order(:)
    integer::i,j,k,n,dest,start,capacity
    logical::modes(size(ieee_all)),flags(size(ieee_all)),ordered
    call sparse_data(x);amount=1;if(present(value))amount=value
    call require(ieee_is_finite(amount),'dummy feature value must be finite')
    call require(x%n_cols<huge(1),'dummy feature count exceeds index capacity')
    call require(int(x%nnz(),int64)+x%n_rows<int(huge(1),int64),'dummy feature storage exceeds index capacity')
    ordered=.true.
    do i=1,x%n_rows
      do j=x%indptr(i)+1,x%indptr(i+1)-1
        if(x%indices(j)<x%indices(j-1))ordered=.false.
      end do
    end do
    capacity=x%nnz()+x%n_rows;z%n_rows=x%n_rows;z%n_cols=x%n_cols+1
    allocate(z%indptr(x%n_rows+1),z%indices(capacity),z%data(capacity));dest=1
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    do i=1,x%n_rows
      n=x%indptr(i+1)-x%indptr(i)+1;allocate(data(n),columns(n))
      data(1)=amount;columns(1)=1
      data(2:)=x%data(x%indptr(i):x%indptr(i+1)-1)
      columns(2:)=x%indices(x%indptr(i):x%indptr(i+1)-1)+1
      if(ordered)then
        order=[(j,j=1,n)]
      else
        order=dummy_column_order(columns)
      end if
      z%indptr(i)=dest;start=dest
      do j=1,n
        k=order(j)
        if(dest>start)then
          if(z%indices(dest-1)==columns(k))then
            z%data(dest-1)=z%data(dest-1)+data(k);cycle
          end if
        end if
        z%indices(dest)=columns(k);z%data(dest)=data(k);dest=dest+1
      end do
      deallocate(data,columns,order)
    end do
    z%indptr(x%n_rows+1)=dest;z%indices=z%indices(:dest-1);z%data=z%data(:dest-1)
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end function
  subroutine norm_controls(norm,axis)
    character(*), intent(in) :: norm
    integer, intent(in) :: axis
    call require(any(norm==[character(3)::'l1','l2','max']),'unknown normalization norm')
    call require(axis==0.or.axis==1,'normalization axis must be zero or one')
  end subroutine
  subroutine sparse_data(x)
    type(csr_matrix), intent(in) :: x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'X must be nonempty')
    call require(all(ieee_is_finite(x%data)),'X contains NaN or infinity')
  end subroutine
  real(dp) function vector_norm(values,norm) result(scale)
    real(dp), intent(in) :: values(:)
    character(*), intent(in) :: norm
    integer :: i
    scale=0
    do i=1,size(values)
      select case(norm)
      case('l1');scale=ieee_difference(scale,-abs(values(i)))
      case('l2');scale=ieee_difference(scale,-ieee_product(values(i),values(i)))
      case('max');scale=max(scale,abs(values(i)))
      end select
    end do
    if(norm=='l2') scale=sqrt(scale)
  end function
  function normalize_dense(x,norm,axis,norms) result(z)
    real(dp), intent(in) :: x(:,:)
    character(*), optional, intent(in) :: norm
    integer, optional, intent(in) :: axis
    real(dp), allocatable, optional, intent(out) :: norms(:)
    real(dp), allocatable :: z(:,:),scales(:)
    character(:), allocatable :: kind
    integer :: along,i,j,n
    call check_x(x)
    kind='l2';if(present(norm)) kind=norm
    along=1;if(present(axis)) along=axis
    call norm_controls(kind,along)
    n=size(x,1);if(along==0) n=size(x,2)
    allocate(scales(n));z=x
    do i=1,n
      if(along==1) then
        scales(i)=vector_norm(x(i,:),kind)
      else
        scales(i)=vector_norm(x(:,i),kind)
      end if
      ! sklearn _handle_zeros_in_scale: dense near-zero norms become ONE.
      if(scales(i)<10*epsilon(1._dp)) scales(i)=1
    end do
    do j=1,size(x,2)
      do i=1,size(x,1)
        if(along==1) then
          z(i,j)=ieee_quotient(x(i,j),scales(i))
        else
          z(i,j)=ieee_quotient(x(i,j),scales(j))
        end if
      end do
    end do
    if(present(norms)) norms=scales
  end function
  function sorted_sparse(x,coalesce) result(z)
    type(csr_matrix), intent(in) :: x
    logical, intent(in) :: coalesce
    type(csr_matrix) :: z
    integer, allocatable :: order(:),work(:)
    integer :: i,j,k,n,left,right,width,start,mid,last,a,b,t,dest,row_start
    z=x;dest=1
    do i=1,x%n_rows
      left=x%indptr(i);right=x%indptr(i+1)-1;n=right-left+1
      allocate(order(n),work(n));order=[(j,j=1,n)];width=1
      do while(width<n)
        start=1
        do while(start<=n)
          mid=start+min(width,n-start+1);last=mid+min(width,n-mid+1)-1
          a=start;b=mid
          do t=start,last
            if(a>=mid) then
              work(t)=order(b);b=b+1
            else if(b>last) then
              work(t)=order(a);a=a+1
            else if(x%indices(left+order(a)-1)<=x%indices(left+order(b)-1)) then
              work(t)=order(a);a=a+1
            else
              work(t)=order(b);b=b+1
            end if
          end do
          start=last+1
        end do
        order=work
        if(width>n/2) exit
        width=2*width
      end do
      z%indptr(i)=dest;row_start=dest
      do j=1,n
        k=left+order(j)-1
        if(coalesce.and.dest>row_start) then
          if(z%indices(dest-1)==x%indices(k)) then
            z%data(dest-1)=ieee_difference(z%data(dest-1),-x%data(k));cycle
          end if
        end if
        z%indices(dest)=x%indices(k);z%data(dest)=x%data(k);dest=dest+1
      end do
      deallocate(order,work)
    end do
    z%indptr(x%n_rows+1)=dest;z%indices=z%indices(:dest-1);z%data=z%data(:dest-1)
  end function
  function normalize_sparse(x,norm,axis,norms) result(z)
    type(csr_matrix), intent(in) :: x
    character(*), optional, intent(in) :: norm
    integer, optional, intent(in) :: axis
    real(dp), allocatable, optional, intent(out) :: norms(:)
    type(csr_matrix) :: z
    real(dp), allocatable :: scales(:)
    character(:), allocatable :: kind
    integer :: along,n,i,k,index
    logical :: divide
    call sparse_data(x)
    kind='l2';if(present(norm)) kind=norm
    along=1;if(present(axis)) along=axis
    call norm_controls(kind,along)
    if(present(norms)) call require(kind=='max','sparse return norms is implemented only for max normalization')
    z=x
    if(kind=='max') then
      ! scipy's min/max reductions canonicalize duplicates, retaining zeros.
      z=sorted_sparse(x,.true.)
    end if
    n=x%n_rows;if(along==0) n=x%n_cols
    allocate(scales(n));scales=0
    do i=1,z%n_rows
      do k=z%indptr(i),z%indptr(i+1)-1
        index=i;if(along==0) index=z%indices(k)
        select case(kind)
        case('l1');scales(index)=ieee_difference(scales(index),-abs(z%data(k)))
        case('l2');scales(index)=ieee_difference(scales(index),-ieee_product(z%data(k),z%data(k)))
        case('max')
          if(ieee_is_nan(z%data(k))) then
            scales(index)=z%data(k)
          else if(.not.ieee_is_nan(scales(index))) then
            scales(index)=max(scales(index),abs(z%data(k)))
          end if
        end select
      end do
    end do
    if(kind=='l2') scales=sqrt(scales)
    do i=1,z%n_rows
      do k=z%indptr(i),z%indptr(i+1)-1
        index=i;if(along==0) index=z%indices(k)
        divide=.true.
        if(.not.ieee_is_nan(scales(index))) divide=scales(index)/=0
        if(divide) z%data(k)=ieee_quotient(z%data(k),scales(index))
      end do
    end do
    ! Source converts axis-zero CSR through CSC; return its CSR ordering.
    if(along==0.and.kind/='max') z=sorted_sparse(z,.false.)
    if(present(norms)) norms=scales
  end function
  function binarize_dense(x,threshold) result(z)
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: threshold
    real(dp), allocatable :: z(:,:)
    real(dp) :: t
    call check_x(x);t=0;if(present(threshold)) t=threshold
    call require(ieee_is_finite(t),'binarization threshold must be finite')
    z=merge(1._dp,0._dp,x>t)
  end function
  function binarize_sparse(x,threshold) result(z)
    type(csr_matrix), intent(in) :: x
    real(dp), optional, intent(in) :: threshold
    type(csr_matrix) :: z
    real(dp) :: t
    integer :: i,k,dest
    call sparse_data(x);t=0;if(present(threshold)) t=threshold
    call require(ieee_is_finite(t),'binarization threshold must be finite')
    call require(t>=0,'cannot binarize a sparse matrix with threshold below zero')
    z=x;dest=1
    do i=1,x%n_rows
      z%indptr(i)=dest
      do k=x%indptr(i),x%indptr(i+1)-1
        if(x%data(k)<=t) cycle
        z%indices(dest)=x%indices(k);z%data(dest)=1;dest=dest+1
      end do
    end do
    z%indptr(x%n_rows+1)=dest;z%indices=z%indices(:dest-1);z%data=z%data(:dest-1)
  end function
  subroutine record_metadata(self,width,names)
    class(stateless_transformer), intent(inout) :: self
    integer, intent(in) :: width
    type(feature_string), optional, intent(in) :: names(:)
    integer :: i
    self%n_features_in_=width
    if(allocated(self%feature_names_in_)) deallocate(self%feature_names_in_)
    if(present(names)) then
      call require(size(names)==width,'stateless transformer fit name count mismatch')
      do i=1,width
        call require(allocated(names(i)%text),'stateless transformer feature name is unallocated')
      end do
      self%feature_names_in_=names
    end if
  end subroutine
  subroutine query_width(self,width)
    class(stateless_transformer), intent(in) :: self
    integer, intent(in) :: width
    if(self%n_features_in_>0) call require(width==self%n_features_in_,'stateless transformer feature count mismatch')
  end subroutine
  function stateless_names(self,input_features) result(names)
    class(stateless_transformer), intent(in) :: self
    type(feature_string), optional, intent(in) :: input_features(:)
    type(feature_string), allocatable :: names(:)
    character(32) :: buffer
    integer :: i
    call require(self%n_features_in_>0,'stateless transformer feature names require fit')
    if(present(input_features)) then
      call query_width(self,size(input_features))
      do i=1,size(input_features)
        call require(allocated(input_features(i)%text),'stateless transformer feature name is unallocated')
      end do
      if(allocated(self%feature_names_in_)) then
        call require(size(input_features)==size(self%feature_names_in_), &
          'stateless transformer input feature name count mismatch')
        do i=1,size(input_features)
          call require(len(input_features(i)%text)==len(self%feature_names_in_(i)%text), &
            'stateless transformer input feature names differ')
          call require(input_features(i)%text==self%feature_names_in_(i)%text, &
            'stateless transformer input feature names differ')
        end do
      end if
      names=input_features
    else if(allocated(self%feature_names_in_)) then
      names=self%feature_names_in_
    else
      call require(self%n_features_in_>0,'stateless transformer feature names require fit or input names')
      allocate(names(self%n_features_in_))
      do i=1,size(names)
        write(buffer,'(i0)') i-1;names(i)%text='x'//trim(buffer)
      end do
    end if
  end function
  subroutine normalizer_fit(self,x,feature_names)
    class(normalizer), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    call norm_controls(self%norm,1);call check_x(x);call record_metadata(self,size(x,2),feature_names)
  end subroutine
  subroutine normalizer_fit_sparse(self,x,feature_names)
    class(normalizer), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    type(feature_string), optional, intent(in) :: feature_names(:)
    call norm_controls(self%norm,1);call sparse_data(x);call record_metadata(self,x%n_cols,feature_names)
  end subroutine
  function normalizer_transform(self,x) result(z)
    class(normalizer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call query_width(self,size(x,2));z=normalize(x,self%norm)
  end function
  function normalizer_transform_sparse(self,x) result(z)
    class(normalizer), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    type(csr_matrix) :: z
    call query_width(self,x%n_cols);z=normalize(x,self%norm)
  end function
  function normalizer_fit_transform(self,x,feature_names) result(z)
    class(normalizer), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp), allocatable :: z(:,:)
    call self%fit(x,feature_names);z=self%transform(x)
  end function
  function normalizer_fit_transform_sparse(self,x,feature_names) result(z)
    class(normalizer), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    type(feature_string), optional, intent(in) :: feature_names(:)
    type(csr_matrix) :: z
    call self%fit(x,feature_names);z=self%transform(x)
  end function
  subroutine binarizer_fit(self,x,feature_names)
    class(binarizer), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    call check_x(x);call record_metadata(self,size(x,2),feature_names)
  end subroutine
  subroutine binarizer_fit_sparse(self,x,feature_names)
    class(binarizer), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    type(feature_string), optional, intent(in) :: feature_names(:)
    call sparse_data(x);call record_metadata(self,x%n_cols,feature_names)
  end subroutine
  function binarizer_transform(self,x) result(z)
    class(binarizer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call query_width(self,size(x,2));z=binarize(x,self%threshold)
  end function
  function binarizer_transform_sparse(self,x) result(z)
    class(binarizer), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    type(csr_matrix) :: z
    call query_width(self,x%n_cols);z=binarize(x,self%threshold)
  end function
  function binarizer_fit_transform(self,x,feature_names) result(z)
    class(binarizer), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp), allocatable :: z(:,:)
    call self%fit(x,feature_names);z=self%transform(x)
  end function
  function binarizer_fit_transform_sparse(self,x,feature_names) result(z)
    class(binarizer), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    type(feature_string), optional, intent(in) :: feature_names(:)
    type(csr_matrix) :: z
    call self%fit(x,feature_names);z=self%transform(x)
  end function
  logical function bridge_fitted(self) result(ok)
    class(stateless_transformer), intent(in) :: self
    ok=.true.
  end function
  integer function bridge_features(self) result(value)
    class(stateless_transformer), intent(in) :: self
    value=self%n_features_in_
  end function
end module
