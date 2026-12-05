! sklearn 1.6.1 impute/_base.py MissingIndicator (BSD-3-Clause).
! Raw CSC masks, logical dense outputs, canonical numeric CSR and workspaces are MIT adapters.
module sklearn_missing_indicator
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix,csr_from_csc
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::missing_indicator
 real(dp),parameter::qnan=transfer(int(z'7FF8000000000000',int64),0._dp)
 type::missing_indicator
  character(16)::features='missing-only'
  logical::error_on_new=.true.
  real(dp)::missing_values=qnan
  integer::n_features_in_=0
  integer,allocatable::features_(:)
 contains
  procedure,private::fit_dense,fit_sparse,dd=>transform_dd,sd=>transform_sd,ds=>transform_ds,ss=>transform_ss
  procedure,private::fit_dd,fit_sd,fit_ds,fit_ss
  procedure,private::fit_csc,cc=>transform_cc,cd=>transform_cd,cs=>transform_cs
  procedure,private::fit_cc,fit_cd,fit_cs
  generic::fit=>fit_dense,fit_sparse,fit_csc
  generic::transform=>dd,ss,cc
  generic::transform_dense=>dd,sd,cd
  generic::transform_csr=>ds,ss,cs
  generic::transform_csc=>cc
  generic::fit_transform=>fit_dd,fit_ss,fit_cc
  generic::fit_transform_dense=>fit_dd,fit_sd,fit_cd
  generic::fit_transform_csr=>fit_ds,fit_ss,fit_cs
  generic::fit_transform_csc=>fit_cc
  procedure::get_feature_names_out=>feature_names
 end type
contains
 subroutine check_csc(self,x)
  class(missing_indicator),intent(in)::self
  type(csc_matrix),intent(in)::x
  call x%validate()
  call require(x%n_rows>0.and.x%n_cols>0,'imputation X must be nonempty')
  if(ieee_is_nan(self%missing_values))then
   call require(all(ieee_is_finite(x%data).or.ieee_is_nan(x%data)),'imputation X contains infinity')
  else
   call require(all(ieee_is_finite(x%data)),'non-NaN imputation marker requires finite X')
   call require(self%missing_values/=0,'sparse indicator does not support missing_values=0; use dense input')
  end if
 end subroutine
 subroutine fit_csc(self,x)
  class(missing_indicator),intent(inout)::self
  type(csc_matrix),intent(in)::x
  type(ieee_status_type)::status
  integer,allocatable::found(:)
  integer::j,n
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call controls(self);call check_csc(self,x);self%n_features_in_=x%n_cols
  allocate(found(x%n_cols));n=0
  do j=1,x%n_cols
   if(self%features=='all')then
    n=n+1;found(n)=j
   else if(any(mask_values(x%data(x%indptr(j):x%indptr(j+1)-1),self%missing_values)))then
    n=n+1;found(n)=j
   end if
  end do
  self%features_=found(:n)
  call ieee_set_status(status)
 end subroutine
 function transform_cc(self,x)result(mask)
  class(missing_indicator),intent(in)::self
  type(csc_matrix),intent(in)::x
  type(csc_matrix)::mask
  type(ieee_status_type)::status
  logical,allocatable::missing(:)
  integer::j,k,original,width,n,dest
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call check_query(self,x%n_cols);call check_csc(self,x)
  call require(all(self%features_>=1).and.all(self%features_<=x%n_cols),'MissingIndicator fitted feature index is out of range')
  missing=mask_values(x%data(:x%nnz()),self%missing_values)
  do j=1,x%n_cols
   if(any(missing(x%indptr(j):x%indptr(j+1)-1)))call check_new(self,j)
  end do
  width=size(self%features_);if(self%features=='all')width=x%n_cols
  call require(width<huge(1),'CSC indicator feature capacity overflow')
  n=0
  do j=1,width
   original=j;if(self%features=='missing-only')original=self%features_(j)
   n=n+count(missing(x%indptr(original):x%indptr(original+1)-1))
  end do
  mask%n_rows=x%n_rows;mask%n_cols=width
  allocate(mask%indptr(width+1),mask%indices(n),mask%data(n));dest=1
  do j=1,width
   original=j;if(self%features=='missing-only')original=self%features_(j)
   mask%indptr(j)=dest
   do k=x%indptr(original),x%indptr(original+1)-1
    if(.not.missing(k))cycle
    mask%indices(dest)=x%indices(k);mask%data(dest)=1;dest=dest+1
   end do
  end do
  mask%indptr(width+1)=dest
  call ieee_set_status(status)
 end function
 function transform_cd(self,x)result(mask)
  class(missing_indicator),intent(in)::self
  type(csc_matrix),intent(in)::x
  logical,allocatable::mask(:,:)
  type(csc_matrix)::raw
  type(ieee_status_type)::status
  integer::j,k
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  raw=transform_cc(self,x)
  call require(int(raw%n_rows,int64)*raw%n_cols<huge(1),'dense indicator result exceeds native array capacity')
  allocate(mask(raw%n_rows,raw%n_cols));mask=.false.
  do j=1,raw%n_cols
   do k=raw%indptr(j),raw%indptr(j+1)-1
    mask(raw%indices(k),j)=.true.
   end do
  end do
  call ieee_set_status(status)
 end function
 function transform_cs(self,x)result(mask)
  class(missing_indicator),intent(in)::self
  type(csc_matrix),intent(in)::x
  type(csr_matrix)::mask,rows
  type(ieee_status_type)::status
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call check_csc(self,x);rows=csr_from_csc(x);mask=transform_ss(self,rows)
  call ieee_set_status(status)
 end function
 function fit_cc(self,x)result(mask)
  class(missing_indicator),intent(inout)::self
  type(csc_matrix),intent(in)::x
  type(csc_matrix)::mask
  type(ieee_status_type)::status
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call self%fit(x);mask=transform_cc(self,x)
  call ieee_set_status(status)
 end function
 function fit_cd(self,x)result(mask)
  class(missing_indicator),intent(inout)::self
  type(csc_matrix),intent(in)::x
  logical,allocatable::mask(:,:)
  type(ieee_status_type)::status
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call self%fit(x);mask=transform_cd(self,x)
  call ieee_set_status(status)
 end function
 function fit_cs(self,x)result(mask)
  class(missing_indicator),intent(inout)::self
  type(csc_matrix),intent(in)::x
  type(csr_matrix)::mask
  type(ieee_status_type)::status
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call self%fit(x);mask=transform_cs(self,x)
  call ieee_set_status(status)
 end function
 subroutine sort_integer(x)
  integer,intent(inout)::x(:)
  integer::start,last,temp
  do start=size(x)/2,1,-1
   call sift(start,size(x))
  end do
  do last=size(x),2,-1
   temp=x(1);x(1)=x(last);x(last)=temp;call sift(1,last-1)
  end do
 contains
  subroutine sift(first,last)
   integer,intent(in)::first,last
   integer::root,child,value
   root=first;value=x(root)
   do while(root<=last/2)
    child=2*root
    if(child<last)then
     if(x(child)<x(child+1))child=child+1
    end if
    if(value>=x(child))exit
    x(root)=x(child);root=child
   end do
   x(root)=value
  end subroutine
 end subroutine
 function unique_columns(x)result(columns)
  integer,intent(in)::x(:)
  integer,allocatable::columns(:),work(:)
  integer::i,n
  work=x;call sort_integer(work);n=0
  do i=1,size(work)
   if(n>0)then
    if(work(i)==work(n))cycle
   end if
   n=n+1;work(n)=work(i)
  end do
  columns=work(:n)
 end function
 integer function slot(columns,value)result(index_)
  integer,intent(in)::columns(:),value
  integer::lo,hi,middle
  index_=0;lo=1;hi=size(columns)
  do while(lo<=hi)
   middle=lo+(hi-lo)/2
   if(columns(middle)==value)then
    index_=middle;return
   else if(columns(middle)<value)then
    lo=middle+1
   else
    hi=middle-1
   end if
  end do
 end function
 subroutine check_dense(self,x)
  class(missing_indicator),intent(in)::self
  real(dp),intent(in)::x(:,:)
  call require(size(x,1)>0.and.size(x,2)>0,'imputation X must be nonempty')
  if(ieee_is_nan(self%missing_values))then
   call require(all(ieee_is_finite(x).or.ieee_is_nan(x)),'imputation X contains infinity')
  else
   call require(all(ieee_is_finite(x)),'non-NaN imputation marker requires finite X')
  end if
 end subroutine
 subroutine check_sparse(self,x)
  class(missing_indicator),intent(in)::self
  type(csr_matrix),intent(in)::x
  call x%validate()
  call require(x%n_rows>0.and.x%n_cols>0,'imputation X must be nonempty')
  if(ieee_is_nan(self%missing_values))then
   call require(all(ieee_is_finite(x%data).or.ieee_is_nan(x%data)),'imputation X contains infinity')
  else
   call require(all(ieee_is_finite(x%data)),'non-NaN imputation marker requires finite X')
   call require(self%missing_values/=0,'sparse indicator does not support missing_values=0; use dense input')
  end if
 end subroutine
 subroutine controls(self)
  class(missing_indicator),intent(in)::self
  call require(self%features=='missing-only'.or.self%features=='all','unknown MissingIndicator features mode')
 end subroutine
 function mask_values(x,marker)result(mask)
  real(dp),intent(in)::x(:),marker
  logical::mask(size(x))
  if(ieee_is_nan(marker))then
   mask=ieee_is_nan(x)
  else
   mask=x==marker
  end if
 end function
 subroutine fit_dense(self,x)
  class(missing_indicator),intent(inout)::self
  real(dp),intent(in)::x(:,:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  integer,allocatable::found(:)
  integer::j,n
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call controls(self);call check_dense(self,x)
  self%n_features_in_=size(x,2);allocate(found(size(x,2)));n=0
  do j=1,size(x,2)
   if(self%features=='all')then
    n=n+1;found(n)=j
   else if(any(mask_values(x(:,j),self%missing_values)))then
    n=n+1;found(n)=j
   end if
  end do
  self%features_=found(:n)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end subroutine
 subroutine fit_sparse(self,x)
  class(missing_indicator),intent(inout)::self
  type(csr_matrix),intent(in)::x
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  integer::j
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call controls(self);call check_sparse(self,x);self%n_features_in_=x%n_cols
  if(self%features=='all')then
   self%features_=[(j,j=1,x%n_cols)]
  else
   self%features_=unique_columns(pack(x%indices,mask_values(x%data,self%missing_values)))
  end if
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end subroutine
 subroutine check_query(self,p)
  class(missing_indicator),intent(in)::self
  integer,intent(in)::p
  call require(allocated(self%features_),'MissingIndicator is not fitted')
  call require(p==self%n_features_in_,'MissingIndicator feature count mismatch');call controls(self)
 end subroutine
 subroutine check_new(self,column)
  class(missing_indicator),intent(in)::self
  integer,intent(in)::column
  if(self%features=='missing-only'.and.self%error_on_new) &
   call require(slot(self%features_,column)>0,'MissingIndicator new missing feature')
 end subroutine
 function transform_dd(self,x)result(mask)
  class(missing_indicator),intent(in)::self
  real(dp),intent(in)::x(:,:)
  logical,allocatable::mask(:,:),column(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  integer::j,width,index_
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call check_query(self,size(x,2));call check_dense(self,x)
  width=size(self%features_);if(self%features=='all')width=size(x,2)
  call require(int(size(x,1),int64)*width<huge(1),'dense indicator result exceeds native array capacity')
  allocate(mask(size(x,1),width));mask=.false.
  do j=1,size(x,2)
   column=mask_values(x(:,j),self%missing_values)
   if(any(column))call check_new(self,j)
   if(self%features=='all')then
    index_=j
   else
    index_=slot(self%features_,j)
   end if
   if(index_>0)mask(:,index_)=column
  end do
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function transform_ss(self,x)result(mask)
  class(missing_indicator),intent(in)::self
  type(csr_matrix),intent(in)::x
  type(csr_matrix)::mask
  logical,allocatable::missing(:)
  integer,allocatable::row(:),indices(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  integer::i,j,k,n,index_,old
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  call check_query(self,x%n_cols);call check_sparse(self,x)
  missing=mask_values(x%data,self%missing_values)
  mask%n_rows=x%n_rows;mask%n_cols=size(self%features_)
  if(self%features=='all')mask%n_cols=x%n_cols
  allocate(mask%indptr(x%n_rows+1),indices(count(missing)))
  allocate(row(maxval(x%indptr(2:)-x%indptr(:x%n_rows))))
  n=0;mask%indptr(1)=1
  do i=1,x%n_rows
   k=0
   do j=x%indptr(i),x%indptr(i+1)-1
    if(.not.missing(j))cycle
    call check_new(self,x%indices(j))
    index_=x%indices(j)
    if(self%features=='missing-only')index_=slot(self%features_,index_)
    if(index_==0)cycle
    k=k+1;row(k)=index_
   end do
   call sort_integer(row(:k));old=0
   do j=1,k
    if(row(j)==old)cycle
    n=n+1;indices(n)=row(j);old=row(j)
   end do
   mask%indptr(i+1)=n+1
  end do
  mask%indices=indices(:n);allocate(mask%data(n));mask%data=1
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 function transform_sd(self,x)result(mask)
  class(missing_indicator),intent(in)::self
  type(csr_matrix),intent(in)::x
  logical,allocatable::mask(:,:)
  type(csr_matrix)::sparse
  integer::i,k
  sparse=transform_ss(self,x)
  call require(int(sparse%n_rows,int64)*sparse%n_cols<huge(1),'dense indicator result exceeds native array capacity')
  allocate(mask(sparse%n_rows,sparse%n_cols));mask=.false.
  do i=1,sparse%n_rows
   do k=sparse%indptr(i),sparse%indptr(i+1)-1
    mask(i,sparse%indices(k))=.true.
   end do
  end do
 end function
 function transform_ds(self,x)result(mask)
  class(missing_indicator),intent(in)::self
  real(dp),intent(in)::x(:,:)
  type(csr_matrix)::mask
  logical,allocatable::dense(:,:)
  integer::i,j,k
  dense=transform_dd(self,x)
  mask%n_rows=size(x,1);mask%n_cols=size(dense,2)
  allocate(mask%indptr(mask%n_rows+1),mask%indices(count(dense)),mask%data(count(dense)))
  k=1;mask%indptr(1)=1
  do i=1,mask%n_rows
   do j=1,mask%n_cols
    if(.not.dense(i,j))cycle
    mask%indices(k)=j;mask%data(k)=1;k=k+1
   end do
   mask%indptr(i+1)=k
  end do
 end function
 function fit_dd(self,x)result(mask)
  class(missing_indicator),intent(inout)::self
  real(dp),intent(in)::x(:,:)
  logical,allocatable::mask(:,:)
  call self%fit(x);mask=transform_dd(self,x)
 end function
 function fit_ds(self,x)result(mask)
  class(missing_indicator),intent(inout)::self
  real(dp),intent(in)::x(:,:)
  type(csr_matrix)::mask
  call self%fit(x);mask=transform_ds(self,x)
 end function
 function fit_sd(self,x)result(mask)
  class(missing_indicator),intent(inout)::self
  type(csr_matrix),intent(in)::x
  logical,allocatable::mask(:,:)
  call self%fit(x);mask=transform_sd(self,x)
 end function
 function fit_ss(self,x)result(mask)
  class(missing_indicator),intent(inout)::self
  type(csr_matrix),intent(in)::x
  type(csr_matrix)::mask
  call self%fit(x);mask=transform_ss(self,x)
 end function
 function feature_names(self,input_features)result(names)
  class(missing_indicator),intent(in)::self
  type(feature_string),optional,intent(in)::input_features(:)
  type(feature_string),allocatable::names(:)
  integer::i,j
  character(48)::text
  call require(allocated(self%features_),'MissingIndicator is not fitted')
  call require(all(self%features_>=1).and.all(self%features_<=self%n_features_in_), &
   'MissingIndicator fitted feature index is out of range')
  if(present(input_features))then
   call require(size(input_features)==self%n_features_in_,'MissingIndicator feature name count mismatch')
   do i=1,size(input_features)
    call require(allocated(input_features(i)%text),'MissingIndicator feature name is unallocated')
   end do
  end if
  allocate(names(size(self%features_)))
  do i=1,size(names)
   j=self%features_(i)
   if(present(input_features))then
    names(i)%text='missingindicator_'//input_features(j)%text
   else
    write(text,'(i0)')j-1;names(i)%text='missingindicator_x'//trim(text)
   end if
  end do
 end function
end module
