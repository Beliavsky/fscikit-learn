! IncrementalPCA update follows sklearn 1.6.1 decomposition/_incremental_pca.py.
! Upstream BSD notice: LICENSES/scikit-learn-COPYING; original contributions MIT.
module sklearn_incremental_pca
  use sklearn_common, only: dp,require,check_x,dense_svd
  use sklearn_sparse, only: csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_ieee_math, only: ieee_quotient
  use sklearn_probability_linalg,only:probability_product,probability_inverse
  use sklearn_feature_name_helpers,only:component_feature_names
  use sklearn_kernel_dispatch, only: kernel_blas_dot,kernel_blas_transpose_column,kernel_blas_self_product
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status, &
    ieee_set_halting_mode,ieee_all
  implicit none
  private
  public :: incremental_pca
  type :: incremental_pca
    integer :: n_components=0,batch_size=0,n_components_=0,batch_size_=0,n_samples_seen_=0,n_features_in_=0
    logical :: whiten=.false.
    real(dp) :: noise_variance_=0
    real(dp), allocatable :: components_(:,:),mean_(:),var_(:),singular_values_(:)
    real(dp), allocatable :: explained_variance_(:),explained_variance_ratio_(:)
  contains
    procedure :: fit_dense=>ipca_fit,fit_csr,fit_csc
    generic :: fit=>fit_dense,fit_csr,fit_csc
    procedure :: partial_fit_dense=>ipca_partial,partial_fit_csr,partial_fit_csc
    generic :: partial_fit=>partial_fit_dense,partial_fit_csr,partial_fit_csc
    procedure :: transform_dense=>ipca_transform,transform_csr,transform_csc
    generic :: transform=>transform_dense,transform_csr,transform_csc
    procedure,private::inverse_dense=>ipca_inverse,inverse_csr,inverse_csc
    generic::inverse_transform=>inverse_dense,inverse_csr,inverse_csc
    procedure :: fit_transform_dense=>ipca_fit_transform,fit_transform_csr,fit_transform_csc
    generic :: fit_transform=>fit_transform_dense,fit_transform_csr,fit_transform_csc
    procedure :: get_covariance=>ipca_covariance
    procedure :: get_precision=>ipca_precision
    procedure :: get_feature_names_out=>ipca_names
  end type
contains
  function csc_rows(x)result(rows)
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::rows
    call x%validate()
    ! Source's default sparse copy and per-query slicing discard spare capacity.
    rows=csr_from_csc(x)
    call require(all(ieee_is_finite(rows%data)),'IncrementalPCA sparse input must be finite')
  end function
  subroutine fit_csc(self,x)
    class(incremental_pca),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::rows
    rows=csc_rows(x);call self%fit(rows)
  end subroutine
  subroutine partial_fit_csc(self,x)
    class(incremental_pca),intent(inout)::self
    type(csc_matrix),intent(in)::x
    call require(.false.,'IncrementalPCA.partial_fit does not support sparse input; use fit for batched conversion')
  end subroutine
  function transform_csc(self,x)result(z)
    class(incremental_pca),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::rows
    real(dp),allocatable::z(:,:)
    rows=csc_rows(x);z=self%transform(rows)
  end function
  function fit_transform_csc(self,x)result(z)
    class(incremental_pca),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::z(:,:)
    call self%fit(x);z=self%transform(x)
  end function
  function inverse_csr(self,z)result(x)
    class(incremental_pca),intent(in)::self
    type(csr_matrix),intent(in)::z
    real(dp),allocatable::x(:,:),components(:,:)
    call require(self%n_samples_seen_>0,'IncrementalPCA is not fitted')
    call check_csr(z)
    call require(z%n_cols==self%n_components_,'IncrementalPCA component width mismatch')
    components=self%components_
    if(self%whiten)components=components*spread(sqrt(self%explained_variance_),2,self%n_features_in_)
    x=z%matmul(components)+spread(self%mean_,1,z%n_rows)
  end function
  function inverse_csc(self,z)result(x)
    class(incremental_pca),intent(in)::self
    type(csc_matrix),intent(in)::z
    type(csr_matrix)::rows
    real(dp),allocatable::x(:,:)
    rows=csc_rows(z);x=self%inverse_transform(rows)
  end function
  function ipca_names(self,input_features)result(names)
    class(incremental_pca),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    character(:),allocatable::names(:)
    call require(allocated(self%components_),'IncrementalPCA is not fitted')
    names=component_feature_names('incrementalpca',self%n_features_in_,size(self%components_,1),input_features)
  end function


  subroutine check_probability_state(self)
    class(incremental_pca),intent(in)::self
    call require(allocated(self%components_).and.allocated(self%explained_variance_), &
      'IncrementalPCA is not fitted')
    call require(size(self%components_,1)==size(self%explained_variance_), &
      'IncrementalPCA variance/component count mismatch')
  end subroutine

  function ipca_covariance(self)result(covariance)
    ! sklearn 1.6.1 decomposition/_base.py _BasePCA.get_covariance.
    class(incremental_pca),intent(in)::self
    real(dp),allocatable::covariance(:,:),components(:,:),difference(:)
    type(ieee_status_type)::status
    integer::p,j
    call check_probability_state(self)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    components=self%components_;p=size(components,2)
    if(self%whiten)components=components*spread(sqrt(self%explained_variance_),2,p)
    difference=self%explained_variance_-self%noise_variance_
    where(.not.(self%explained_variance_>self%noise_variance_))difference=0
    covariance=probability_product(transpose(components)*spread(difference,1,p),components)
    do j=1,p
      covariance(j,j)=covariance(j,j)+self%noise_variance_
    end do
    call ieee_set_status(status)
  end function



  function ipca_precision(self)result(precision)
    ! Preserve the Source zero-component and zero-noise branches, followed
    ! by its matrix inversion lemma rather than a pseudoinverse substitute.
    class(incremental_pca),intent(in)::self
    real(dp),allocatable::precision(:,:),components(:,:),difference(:),middle(:,:)
    type(ieee_status_type)::status
    integer::p,k,j
    call check_probability_state(self)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    p=size(self%components_,2);k=size(self%components_,1)
    if(self%n_components_==0)then
      allocate(precision(p,p));precision=0
      do j=1,p
        precision(j,j)=1
      end do
      precision=precision/self%noise_variance_
    else if(self%noise_variance_==0)then
      precision=probability_inverse(self%get_covariance())
    else
      components=self%components_
      if(self%whiten)components=components*spread(sqrt(self%explained_variance_),2,p)
      difference=self%explained_variance_-self%noise_variance_
      where(.not.(self%explained_variance_>self%noise_variance_))difference=0
      middle=kernel_blas_self_product(components)/self%noise_variance_
      do j=1,k
        middle(j,j)=middle(j,j)+1/difference(j)
      end do
      precision=probability_product(probability_product(transpose(components),probability_inverse(middle)),components)
      precision=precision/(-self%noise_variance_**2)
      do j=1,p
        precision(j,j)=precision(j,j)+1/self%noise_variance_
      end do
    end if
    call ieee_set_status(status)
  end function

  subroutine check_csr(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'IncrementalPCA sparse input must be nonempty')
    call require(all(ieee_is_finite(x%data)),'IncrementalPCA sparse input must be finite')
  end subroutine

  function dense_batch(x,first,last)result(batch)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::first,last
    real(dp),allocatable::batch(:,:)
    integer::i,j
    allocate(batch(last-first+1,x%n_cols));batch=0
    do i=first,last
      do j=x%indptr(i),x%indptr(i+1)-1
        batch(i-first+1,x%indices(j))=batch(i-first+1,x%indices(j))+x%data(j)
      end do
    end do
  end function

  subroutine fit_csr(self,x)
    class(incremental_pca),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::batch(:,:)
    integer::first,last,b
    call check_csr(x)
    call require(self%batch_size>=0,'IncrementalPCA batch_size must be nonnegative')
    b=self%batch_size;if(b==0)b=5*x%n_cols
    self%batch_size_=b;self%n_samples_seen_=0
    first=1
    do while(first<=x%n_rows)
      last=min(x%n_rows,first+b-1)
      if(x%n_rows-last<self%n_components)last=x%n_rows
      batch=dense_batch(x,first,last);call self%partial_fit(batch)
      first=last+1
    end do
  end subroutine

  subroutine partial_fit_csr(self,x)
    class(incremental_pca),intent(inout)::self
    type(csr_matrix),intent(in)::x
    call require(.false.,'IncrementalPCA.partial_fit does not support sparse input; use fit for batched conversion')
  end subroutine

  function transform_csr(self,x)result(z)
    class(incremental_pca),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::z(:,:),batch(:,:)
    integer::first,last
    call require(self%n_samples_seen_>0,'IncrementalPCA is not fitted')
    call check_csr(x)
    call require(x%n_cols==self%n_features_in_,'IncrementalPCA feature count mismatch')
    call require(self%batch_size_>0,'IncrementalPCA sparse transform requires a fitted batch size')
    allocate(z(x%n_rows,self%n_components_));first=1
    do while(first<=x%n_rows)
      last=min(x%n_rows,first+self%batch_size_-1)
      if(x%n_rows-last<self%n_components)last=x%n_rows
      batch=dense_batch(x,first,last);z(first:last,:)=self%transform(batch)
      first=last+1
    end do
  end function

  function fit_transform_csr(self,x)result(z)
    class(incremental_pca),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::z(:,:)
    call self%fit(x);z=self%transform(x)
  end function

  subroutine ipca_fit(self,x)
    class(incremental_pca), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: first,last,n,b
    call check_x(x); n=size(x,1)
    call require(self%batch_size>=0,'IncrementalPCA batch_size must be nonnegative')
    b=self%batch_size
    if(b==0) b=5*size(x,2)
    self%batch_size_=b; self%n_samples_seen_=0
    first=1
    do while(first<=n)
      last=min(n,first+b-1)
      if(n-last<self%n_components) last=n
      call self%partial_fit(x(first:last,:))
      first=last+1
    end do
  end subroutine

  subroutine ipca_partial(self,x)
    class(incremental_pca), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: batch_mean(:),batch_m2(:),delta(:),new_mean(:),new_var(:),a(:,:),s(:),u(:,:),v(:,:),right(:,:)
    real(dp) :: total_variance
    integer :: n,p,k,old,total,m,rank,j
    call check_x(x); n=size(x,1); p=size(x,2); old=self%n_samples_seen_
    call require(self%n_components>=0.and.self%n_components<=p,'invalid IncrementalPCA n_components')
    k=self%n_components
    if(old==0) then
      if(k==0) k=min(n,p)
      call require(k<=n,'IncrementalPCA first batch is smaller than n_components')
    else
      call require(p==self%n_features_in_,'IncrementalPCA feature count mismatch')
      if(k==0) k=self%n_components_
      call require(k==self%n_components_,'IncrementalPCA component count changed')
    end if
    total=old+n; batch_mean=sum(x,dim=1)/n
    batch_m2=sum((x-spread(batch_mean,1,n))**2,dim=1)
    batch_m2=batch_m2-sum(x-spread(batch_mean,1,n),dim=1)**2/n
    if(old==0) then
      new_mean=batch_mean; new_var=batch_m2/n; a=x-spread(batch_mean,1,n)
    else
      delta=batch_mean-self%mean_; new_mean=(old*self%mean_+sum(x,dim=1))/total
      new_var=(old*self%var_+batch_m2+delta**2*(real(old,dp)/total)*n)/total
      allocate(a(k+n+1,p))
      a(:k,:)=self%components_*spread(self%singular_values_,2,p)
      a(k+1:k+n,:)=x-spread(batch_mean,1,n)
      a(k+n+1,:)=-sqrt((real(old,dp)/total)*n)*delta
    end if
    m=size(a,1);rank=min(m,p)
    if(m<p-m)then
      ! Factor the transpose to keep the Jacobi system at the batch rank.
      ! Its thin left vectors are the original right singular vectors.
      ! Near-square updates keep the established path: p**2 <= 2*m*p there.
      allocate(s(m),v(p,m),right(m,m))
      call dense_svd(transpose(a),s,v,right)
      call complete_thin_columns(v)
      do j=1,m
        if(v(maxloc(abs(v(:,j)),dim=1),j)<0)v(:,j)=-v(:,j)
      end do
    else
      allocate(s(p),u(m,p),v(p,p));call dense_svd(a,s,u,v)
    end if
    self%components_=transpose(v(:,:k)); self%singular_values_=s(:k)
    self%mean_=new_mean; self%var_=new_var
    self%explained_variance_=[(ieee_quotient(s(j)**2,real(total-1,dp)),j=1,k)]
    total_variance=sum(new_var*total)
    self%explained_variance_ratio_=[(ieee_quotient(s(j)**2,total_variance),j=1,k)]
    self%noise_variance_=0
    if(k/=n.and.k/=p)then
      self%noise_variance_=ieee_value(0._dp,ieee_quiet_nan)
      if(k<rank)self%noise_variance_=sum([(ieee_quotient(s(j)**2,real(total-1,dp)),j=k+1,rank)])/(rank-k)
    end if
    self%n_samples_seen_=total; self%n_features_in_=p; self%n_components_=k
  end subroutine

  subroutine complete_thin_columns(a)
    real(dp),intent(inout)::a(:,:)
    real(dp),allocatable::norms(:),candidate(:)
    real(dp)::length
    integer::j,index,pass
    allocate(norms(size(a,1)),candidate(size(a,1)))
    do j=1,size(a,2)
      if(sum(a(:,j)**2)>0)cycle
      norms=1-sum(a(:,:j-1)**2,dim=2);index=maxloc(norms,dim=1)
      candidate=0;candidate(index)=1
      do pass=1,2
        candidate=candidate-matmul(a(:,:j-1),matmul(transpose(a(:,:j-1)),candidate))
      end do
      length=sqrt(sum(candidate*candidate))
      call require(length>epsilon(1._dp),'IncrementalPCA thin null basis completion failed')
      a(:,j)=candidate/length
    end do
  end subroutine

  function ipca_transform(self,x) result(z)
    class(incremental_pca), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    real(dp) :: scale,center
    integer :: i,j
    call require(self%n_samples_seen_>0,'IncrementalPCA is not fitted'); call check_x(x)
    call require(size(x,2)==self%n_features_in_,'IncrementalPCA feature count mismatch')
    allocate(z(size(x,1),size(self%components_,1)))
    do j=1,size(z,2)
      center=kernel_blas_transpose_column(self%mean_,self%components_(j,:),j,size(z,2))
      do i=1,size(z,1)
        z(i,j)=kernel_blas_dot(x(i,:),self%components_(j,:),size(x,1),size(z,2),i,j)-center
      end do
    end do
    if(self%whiten)then
      do j=1,size(z,2)
        scale=sqrt(self%explained_variance_(j))
        if(.not.ieee_is_nan(scale))scale=max(scale,epsilon(1._dp))
        do i=1,size(z,1)
          z(i,j)=ieee_quotient(z(i,j),scale)
        end do
      end do
    end if
  end function

  function ipca_inverse(self,z) result(x)
    class(incremental_pca), intent(in) :: self
    real(dp), intent(in) :: z(:,:)
    real(dp), allocatable :: x(:,:),work(:,:)
    call require(self%n_samples_seen_>0,'IncrementalPCA is not fitted'); call check_x(z)
    call require(size(z,2)==self%n_components_,'IncrementalPCA component width mismatch')
    work=z
    if(self%whiten) work=work*spread(sqrt(self%explained_variance_),1,size(z,1))
    x=matmul(work,self%components_)+spread(self%mean_,1,size(z,1))
  end function

  function ipca_fit_transform(self,x) result(z)
    class(incremental_pca), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call self%fit(x); z=self%transform(x)
  end function
end module
