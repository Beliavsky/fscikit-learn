! IncrementalPCA update follows sklearn 1.6.1 decomposition/_incremental_pca.py.
! Upstream BSD notice: LICENSES/scikit-learn-COPYING; original contributions MIT.
module sklearn_incremental_pca
  use sklearn_common, only: dp,require,check_x,dense_svd
  use sklearn_sparse, only: csr_matrix
  use sklearn_ieee_math, only: ieee_quotient
  use sklearn_feature_name_helpers,only:component_feature_names
  use sklearn_kernel_dispatch, only: kernel_blas_dot,kernel_blas_transpose_column,kernel_blas_self_product
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_fma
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
    procedure :: fit_dense=>ipca_fit,fit_csr
    generic :: fit=>fit_dense,fit_csr
    procedure :: partial_fit_dense=>ipca_partial,partial_fit_csr
    generic :: partial_fit=>partial_fit_dense,partial_fit_csr
    procedure :: transform_dense=>ipca_transform,transform_csr
    generic :: transform=>transform_dense,transform_csr
    procedure :: inverse_transform=>ipca_inverse
    procedure :: fit_transform_dense=>ipca_fit_transform,fit_transform_csr
    generic :: fit_transform=>fit_transform_dense,fit_transform_csr
    procedure :: get_covariance=>ipca_covariance
    procedure :: get_precision=>ipca_precision
    procedure :: get_feature_names_out=>ipca_names
  end type
contains
  function ipca_names(self,input_features)result(names)
    class(incremental_pca),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    character(:),allocatable::names(:)
    call require(allocated(self%components_),'IncrementalPCA is not fitted')
    names=component_feature_names('incrementalpca',self%n_features_in_,size(self%components_,1),input_features)
  end function

  function probability_product(a,b)result(product)
    real(dp),intent(in)::a(:,:),b(:,:)
    real(dp)::product(size(a,1),size(b,2))
    integer::i,j
    do j=1,size(b,2)
      do i=1,size(a,1)
        product(i,j)=kernel_blas_dot(a(i,:),b(:,j),size(a,1),size(b,2),i,j)
      end do
    end do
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

  function probability_inverse(a)result(inverse)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::inverse(:,:),lu(:,:),rhs(:)
    integer,allocatable::pivots(:)
    integer::n,i,j,k,info
    real(dp)::temp
    call require(all(ieee_is_finite(a)),'IncrementalPCA precision inverse requires finite values')
    call probability_lu(a,lu,pivots,info)
    call require(info==0,'IncrementalPCA precision covariance is singular')
    n=size(a,1);allocate(inverse(n,n),rhs(n))
    do j=1,n
      rhs=0;rhs(j)=1
      do k=1,n
        i=pivots(k);temp=rhs(k);rhs(k)=rhs(i);rhs(i)=temp
      end do
      do i=1,n
        rhs(i)=rhs(i)-dot_product(lu(i,:i-1),rhs(:i-1))
      end do
      do i=n,1,-1
        rhs(i)=(rhs(i)-dot_product(lu(i,i+1:),rhs(i+1:)))/lu(i,i)
      end do
      inverse(:,j)=rhs
    end do
  end function

  subroutine probability_lu(a,lu,pivots,info)
    ! SciPy's OpenBLAS 0.3.28 GETF2_K, including strided DDOT and GEMV_N
    ! reduction order. Copyright 2009/2010 The University of Texas at Austin;
    ! GEMV/DDOT Copyright (c) 2014 The OpenBLAS Project. BSD notices are
    ! retained in LICENSES/OpenBLAS-level3-BSD and OpenBLAS-LICENSE.
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable,intent(out)::lu(:,:)
    integer,allocatable,intent(out)::pivots(:)
    integer,intent(out)::info
    integer::n,j,i,k,p,whole,first,count,l
    real(dp)::temp,inverse,part,lane(2)
    n=size(a,1);lu=a;allocate(pivots(n));info=0
    do j=1,n
      do i=1,j-1
        p=pivots(i);temp=lu(i,j);lu(i,j)=lu(p,j);lu(p,j)=temp
      end do
      do i=2,j-1
        whole=i-1-mod(i-1,4);lane=0
        do first=1,whole,4
          do l=0,1
            part=ieee_fma(lu(i,first+l),lu(first+l,j),lu(i,first+l+2)*lu(first+l+2,j))
            lane(l+1)=lane(l+1)+part
          end do
        end do
        do k=whole+1,i-1
          lane(1)=ieee_fma(lu(i,k),lu(k,j),lane(1))
        end do
        lu(i,j)=lu(i,j)-(lane(1)+lane(2))
      end do
      whole=n-j+1-mod(n-j+1,4)
      do i=j,n
        if(i<j+whole)then
          first=1
          do while(j-first>=2)
            count=2;if(j-first>=4)count=4
            part=ieee_fma(lu(i,first),lu(first,j),lu(i,first+1)*lu(first+1,j))
            do k=first+2,first+count-1
              part=ieee_fma(lu(i,k),lu(k,j),part)
            end do
            lu(i,j)=lu(i,j)-part;first=first+count
          end do
          if(first<j)lu(i,j)=lu(i,j)-lu(i,first)*lu(first,j)
        else
          part=0
          do k=1,j-1
            part=ieee_fma(lu(i,k),lu(k,j),part)
          end do
          lu(i,j)=lu(i,j)-part
        end if
      end do
      p=j-1+maxloc(abs(lu(j:,j)),dim=1);pivots(j)=p
      if(lu(p,j)==0)then
        if(info==0)info=j
      else if(abs(lu(p,j))>=tiny(1._dp))then
        inverse=1/lu(p,j)
        do k=1,j
          temp=lu(j,k);lu(j,k)=lu(p,k);lu(p,k)=temp
        end do
        lu(j+1:,j)=lu(j+1:,j)*inverse
      end if
    end do
  end subroutine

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
    real(dp), allocatable :: batch_mean(:),batch_m2(:),delta(:),new_mean(:),new_var(:),a(:,:),s(:),u(:,:),v(:,:)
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
    m=size(a,1); rank=min(m,p); allocate(s(p),u(m,p),v(p,p))
    call dense_svd(a,s,u,v)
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
