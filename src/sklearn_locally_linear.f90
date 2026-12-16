! Dense standard/Hessian/modified LLE and LTSA adapted from sklearn/manifold/_locally_linear.py.
! See THIRD_PARTY_NOTICES.md for upstream BSD-3-Clause attribution.
module sklearn_locally_linear
  use sklearn_neighbors,only:nearest_neighbors,lle_neighbor_input
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_shift_invert,only:dense_shift_invert
  use sklearn_feature_extraction,only:feature_string
  use sklearn_common
  use sklearn_lle_variants, only: lle_hessian_alignment,lle_modified_alignment
  use sklearn_model_distances, only: pairwise_distances
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: locally_linear_embedding,lle_result
  type::lle_result
    real(dp),allocatable::embedding(:,:)
    real(dp)::reconstruction_error=0
  end type
  type :: locally_linear_embedding
    integer :: n_neighbors=5,n_components=2
    character(16)::neighbors_algorithm='auto',neighbors_method_='auto'
    type(nearest_neighbors),private::neighbor_search_
    logical,private::neighbor_search_fitted_=.false.
    character(8)::eigen_solver='auto',eigen_solver_used_=''
    real(dp)::tol=1.e-6_dp
    integer::max_iter=100,random_state=0
    integer :: n_features_in_=0,n_features_out_=0
    real(dp) :: reg=1.e-3_dp,reconstruction_error_=0,hessian_tol=1.e-4_dp,modified_tol=1.e-12_dp
    character(8) :: method='standard'
    real(dp), allocatable :: embedding_(:,:),x_fit_(:,:),weights_(:,:)
    integer, allocatable :: neighbors_(:,:)
  contains
    procedure :: fit=>lle_fit
    procedure :: fit_transform=>lle_fit_transform
    procedure :: transform=>lle_transform
    procedure :: get_feature_names_out=>lle_names
  end type
  interface locally_linear_embedding
    module procedure lle_function_seed,lle_function_stream,lle_neighbors_seed,lle_neighbors_stream
  end interface

contains
  function lle_configuration(n_neighbors,n_components,reg,eigen_solver,tol,max_iter,method,hessian_tol,modified_tol,seed)result(model)
    integer,intent(in)::n_neighbors,n_components
    real(dp),optional,intent(in)::reg,tol,hessian_tol,modified_tol
    integer,optional,intent(in)::max_iter,seed
    character(*),optional,intent(in)::eigen_solver,method
    type(locally_linear_embedding)::model
    call require(n_neighbors>0.and.n_neighbors<huge(1),'functional LLE n_neighbors must be positive and finite-width')
    model%n_neighbors=n_neighbors;model%n_components=n_components
    if(present(reg))model%reg=reg
    if(present(tol))model%tol=tol
    if(present(hessian_tol))model%hessian_tol=hessian_tol
    if(present(modified_tol))model%modified_tol=modified_tol
    if(present(max_iter))model%max_iter=max_iter
    if(present(seed))model%random_state=seed
    if(present(eigen_solver))then
      call require(len_trim(eigen_solver)<=len(model%eigen_solver),'functional LLE eigen_solver text exceeds field width')
      model%eigen_solver=eigen_solver
    end if
    if(present(method))then
      call require(len_trim(method)<=len(model%method),'functional LLE method text exceeds field width')
      model%method=method
    end if
  end function
  function lle_function_result(model,x,indices,rng)result(answer)
    type(locally_linear_embedding),intent(inout)::model
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::indices(:,:)
    type(legacy_random_state),optional,intent(inout)::rng
    type(lle_result)::answer
    call lle_fit_core(model,x,rng,indices)
    answer%embedding=model%embedding_;answer%reconstruction_error=model%reconstruction_error_
  end function
  function lle_function_seed(x,n_neighbors,n_components,reg,eigen_solver,tol,max_iter,method,hessian_tol,modified_tol,random_state)result(answer)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::n_neighbors,n_components
    real(dp),optional,intent(in)::reg,tol,hessian_tol,modified_tol
    integer,optional,intent(in)::max_iter
    character(*),optional,intent(in)::eigen_solver,method
    integer,optional,intent(in)::random_state
    type(locally_linear_embedding)::model
    type(lle_result)::answer
    real(dp),allocatable::features(:,:)
    integer,allocatable::indices(:,:)
    type(nearest_neighbors)::search
    model=lle_configuration(n_neighbors,n_components,reg,eigen_solver,tol,max_iter,method,hessian_tol,modified_tol,random_state)
    search%n_neighbors=n_neighbors+1;call search%fit(x)
    call lle_neighbor_input(search,n_neighbors,features,indices,.false.)
    answer=lle_function_result(model,features,indices)
  end function
  function lle_function_stream(x,n_neighbors,n_components,random_state,reg,eigen_solver,tol,max_iter,method,hessian_tol,modified_tol)result(answer)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::n_neighbors,n_components
    real(dp),optional,intent(in)::reg,tol,hessian_tol,modified_tol
    integer,optional,intent(in)::max_iter
    character(*),optional,intent(in)::eigen_solver,method
    type(legacy_random_state),intent(inout)::random_state
    type(locally_linear_embedding)::model
    type(lle_result)::answer
    real(dp),allocatable::features(:,:)
    integer,allocatable::indices(:,:)
    type(nearest_neighbors)::search
    model=lle_configuration(n_neighbors,n_components,reg,eigen_solver,tol,max_iter,method,hessian_tol,modified_tol)
    search%n_neighbors=n_neighbors+1;call search%fit(x)
    call lle_neighbor_input(search,n_neighbors,features,indices,.false.)
    answer=lle_function_result(model,features,indices,random_state)
  end function
  function lle_neighbors_seed(x,n_neighbors,n_components,reg,eigen_solver,tol,max_iter,method,hessian_tol,modified_tol,random_state)result(answer)
    type(nearest_neighbors),intent(in)::x
    integer,intent(in)::n_neighbors,n_components
    real(dp),optional,intent(in)::reg,tol,hessian_tol,modified_tol
    integer,optional,intent(in)::max_iter
    character(*),optional,intent(in)::eigen_solver,method
    integer,optional,intent(in)::random_state
    type(locally_linear_embedding)::model
    type(lle_result)::answer
    real(dp),allocatable::features(:,:)
    integer,allocatable::indices(:,:)
    model=lle_configuration(n_neighbors,n_components,reg,eigen_solver,tol,max_iter,method,hessian_tol,modified_tol,random_state)
    call lle_neighbor_input(x,n_neighbors,features,indices,model%method=='hessian'.or.model%method=='ltsa')
    answer=lle_function_result(model,features,indices)
  end function
  function lle_neighbors_stream(x,n_neighbors,n_components,random_state,reg,eigen_solver,tol,max_iter,method,hessian_tol,modified_tol)result(answer)
    type(nearest_neighbors),intent(in)::x
    integer,intent(in)::n_neighbors,n_components
    real(dp),optional,intent(in)::reg,tol,hessian_tol,modified_tol
    integer,optional,intent(in)::max_iter
    character(*),optional,intent(in)::eigen_solver,method
    type(legacy_random_state),intent(inout)::random_state
    type(locally_linear_embedding)::model
    type(lle_result)::answer
    real(dp),allocatable::features(:,:)
    integer,allocatable::indices(:,:)
    model=lle_configuration(n_neighbors,n_components,reg,eigen_solver,tol,max_iter,method,hessian_tol,modified_tol)
    call lle_neighbor_input(x,n_neighbors,features,indices,model%method=='hessian'.or.model%method=='ltsa')
    answer=lle_function_result(model,features,indices,random_state)
  end function
  function barycenter(point,neighbors,reg) result(weights)
    real(dp), intent(in) :: point(:),neighbors(:,:),reg
    real(dp) :: weights(size(neighbors,1)),local(size(neighbors,1),size(neighbors,2))
    real(dp) :: gram(size(neighbors,1),size(neighbors,1)),trace,penalty,denom
    integer :: j,k
    k=size(neighbors,1); local=neighbors-spread(point,1,k); gram=matmul(local,transpose(local)); trace=0
    do j=1,k
      trace=trace+gram(j,j)
    end do
    penalty=reg
    if(trace>0) penalty=reg*trace
    do j=1,k
      gram(j,j)=gram(j,j)+penalty
    end do
    weights=solve_system(gram,spread(1._dp,1,k)); denom=sum(weights)
    call require(abs(denom)>tiny(1._dp),'LLE zero barycentric weight sum')
    weights=weights/denom
  end function
  subroutine lle_fit(self,x,random_state)
    class(locally_linear_embedding),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    call lle_fit_core(self,x,random_state)
  end subroutine
  subroutine lle_fit_core(self,x,random_state,neighbor_indices)
    class(locally_linear_embedding), intent(inout) :: self
    integer,optional,intent(in)::neighbor_indices(:,:)
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    type(legacy_random_state),target::rng
    type(legacy_random_state),pointer::active
    real(dp),allocatable::initial(:)
    character(120)::message
    integer::info,factor_info
    real(dp), allocatable :: w(:,:),alignment(:,:),values(:),vectors(:,:),neighbor_features(:,:)
    integer,allocatable::prepared_indices(:,:)
    type(nearest_neighbors)::empty_search
    real(dp), allocatable :: local(:,:),local_values(:),local_vectors(:,:),projector(:,:)
    integer, allocatable :: order(:)
    integer :: n,p,k,d,i,j,a,b,column
    call check_x(x); n=size(x,1); p=size(x,2); k=self%n_neighbors; d=self%n_components
    call require(any(self%neighbors_algorithm==[character(16)::'auto','brute','kd_tree','ball_tree']),'invalid LLE neighbors_algorithm')
    call require(any(self%eigen_solver==[character(8)::'auto','dense','arpack']),'invalid LLE eigen_solver')
    call require(ieee_is_finite(self%tol).and.self%tol>=0,'LLE tol must be finite and nonnegative')
    call require(self%max_iter>0,'LLE max_iter must be positive')
    if(.not.present(random_state))call require(self%random_state>=0,'LLE random_state must be nonnegative')
    self%eigen_solver_used_=self%eigen_solver
    if(self%eigen_solver=='auto')then
      self%eigen_solver_used_='dense'
      if(n>200.and.d+1<10)self%eigen_solver_used_='arpack'
    end if
    call require(k>0.and.k<n,'LLE requires 0 < n_neighbors < n_samples')
    call require(d>0.and.d<=p.and.d<n,'invalid LLE n_components')
    call require(ieee_is_finite(self%reg),'invalid LLE regularization')
    call require(self%reg>=0,'invalid LLE regularization')
    call require(ieee_is_finite(self%hessian_tol),'LLE hessian_tol must be finite')
    call require(self%hessian_tol>=0,'LLE hessian_tol must be nonnegative')
    call require(ieee_is_finite(self%modified_tol),'LLE modified_tol must be finite')
    call require(self%modified_tol>=0,'LLE modified_tol must be nonnegative')
    call require(self%method=='standard'.or.self%method=='ltsa'.or.self%method=='hessian'.or. &
      self%method=='modified','unsupported LLE method')
    if(self%method=='ltsa') call require(k>d,'LTSA needs n_neighbors > n_components')
    self%n_features_in_=p;self%n_features_out_=d
    self%x_fit_=x
    self%neighbor_search_=empty_search;self%neighbor_search_fitted_=.false.;self%neighbors_method_='auto'
    if(.not.present(neighbor_indices))then
      self%neighbor_search_%n_neighbors=k;self%neighbor_search_%algorithm=self%neighbors_algorithm
      call self%neighbor_search_%fit(x)
      call lle_neighbor_input(self%neighbor_search_,k,neighbor_features,prepared_indices,.false.)
      self%neighbors_method_=self%neighbor_search_%fit_method_;self%neighbor_search_fitted_=.true.
    end if
    if(allocated(self%neighbors_)) deallocate(self%neighbors_,self%weights_)
    allocate(self%neighbors_(n,k),self%weights_(n,k),w(n,n),alignment(n,n)); w=0; alignment=0
    self%weights_=0
    do i=1,n
      if(present(neighbor_indices))then
        call require(all(shape(neighbor_indices)==[n,k]),'functional LLE neighbor shape mismatch')
        order=neighbor_indices(i,:)
        call require(all(order>=1).and.all(order<=n),'functional LLE neighbor index out of bounds')
      else
        order=prepared_indices(i,:)
      end if
      self%neighbors_(i,:)=order(:k)
      if(self%method=='standard') then
        self%weights_(i,:)=barycenter(x(i,:),x(order(:k),:),self%reg)
        w(i,order(:k))=self%weights_(i,:)
      end if
    end do
    if(self%method=='standard') then
      if(self%eigen_solver=='dense')then
        alignment=matmul(transpose(w),w)-transpose(w)-w
        do i=1,n
          alignment(i,i)=alignment(i,i)+1
        end do
      else
        w=-w
        do i=1,n
          w(i,i)=w(i,i)+1
        end do
        alignment=matmul(transpose(w),w)
      end if
    else if(self%method=='hessian') then
      alignment=lle_hessian_alignment(x,self%neighbors_,d,self%hessian_tol)
    else if(self%method=='modified') then
      alignment=lle_modified_alignment(x,self%neighbors_,d,self%modified_tol)
    else
      allocate(local_values(k),local_vectors(k,k))
      do i=1,n
        order=self%neighbors_(i,:); local=x(order,:)
        local=local-spread(sum(local,dim=1)/k,1,k)
        call symmetric_eigen(matmul(local,transpose(local)),local_values,local_vectors)
        projector=matmul(local_vectors(:,:d),transpose(local_vectors(:,:d)))+1._dp/k
        do a=1,k
          do b=1,k
            alignment(order(a),order(b))=alignment(order(a),order(b))-projector(a,b)
          end do
          alignment(order(a),order(a))=alignment(order(a),order(a))+1
        end do
      end do
    end if
    if(self%eigen_solver_used_=='arpack')then
      if(present(random_state))then
        active=>random_state
      else
        call rng%seed(self%random_state);active=>rng
      end if
      allocate(initial(n))
      do i=1,n
        initial(i)=2*active%uniform()-1
      end do
      ! Source creates v0 before sparse eigsh rejects a full-width request.
      call require(d+1<n,'LLE ARPACK requires n_components+1 < n_samples')
      call dense_shift_invert(alignment,d+1,initial,0._dp,self%tol,values,vectors,info,factor_info,self%max_iter)
      if(factor_info/=0)then
        write(message,'(a,i0)')'LLE ARPACK alignment factorization failed with info=',factor_info
        call require(.false.,trim(message))
      end if
      if(info/=0)then
        write(message,'(a,i0)')'LLE ARPACK iteration/extraction failed with info=',info
        call require(.false.,trim(message))
      end if
      self%embedding_=vectors(:,2:d+1);self%reconstruction_error_=sum(values(2:d+1))
    else
      allocate(values(n),vectors(n,n));call symmetric_eigen(alignment,values,vectors)
      ! Dense Source eigh selects ascending indices [1,d], then sorts their magnitudes.
      order=[(n-j,j=1,d)];order=order(argsort(abs(values(order))))
      self%embedding_=vectors(:,order);self%reconstruction_error_=sum(values(order))
    end if
  end subroutine
  function lle_names(self,input_features)result(names)
    class(locally_linear_embedding),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:)
    character(32)::suffix
    integer::i
    call require(allocated(self%embedding_),'LocallyLinearEmbedding is not fitted')
    if(present(input_features))call require(size(input_features)==self%n_features_in_, &
      'LocallyLinearEmbedding input feature name count mismatch')
    allocate(names(self%n_features_out_))
    do i=1,size(names)
      write(suffix,'(i0)')i-1;names(i)%text='locallylinearembedding'//trim(suffix)
    end do
  end function
  function lle_transform(self,x) result(z)
    class(locally_linear_embedding), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:),distances(:,:),weights(:)
    integer,allocatable::indices(:,:)
    integer :: i,k
    call require(allocated(self%embedding_).and.self%neighbor_search_fitted_,'LLE is not fitted')
    call check_xy(transpose(x),size(self%x_fit_,2));k=self%n_neighbors
    call require(k>0.and.k<=size(self%x_fit_,1),'LLE query n_neighbors exceeds fitted samples')
    call require(self%n_components>=0,'LLE query n_components must be nonnegative')
    call require(self%n_components==size(self%embedding_,2).or.size(self%embedding_,2)==1, &
      'LLE query n_components cannot receive the fitted embedding')
    call require(ieee_is_finite(self%reg),'invalid LLE regularization')
    call self%neighbor_search_%kneighbors(x,distances,indices,n_neighbors=k)
    allocate(z(size(x,1),self%n_components))
    do i=1,size(x,1)
      weights=barycenter(x(i,:),self%x_fit_(indices(i,:),:),self%reg)
      if(size(self%embedding_,2)==1)then
        z(i,:)=sum(weights*self%embedding_(indices(i,:),1))
      else
        z(i,:)=matmul(weights,self%embedding_(indices(i,:),:))
      end if
    end do
  end function
  function lle_fit_transform(self,x,random_state) result(z)
    class(locally_linear_embedding), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: z(:,:)
    call self%fit(x,random_state); z=self%embedding_
  end function
end module
