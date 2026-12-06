! sklearn 1.6.1 semi_supervised/_label_propagation.py (retained BSD attribution).
! Owned CSR storage and typed query adapters are original MIT contributions.
module sklearn_semi_supervised
  use sklearn_self_training,only:self_training_classifier
  use sklearn_common
  use sklearn_metrics,only:accuracy_score
  use sklearn_stateless_preprocessing,only:sorted_sparse
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_kernel_dispatch,only:pairwise_kernels,kernel_blas_dot
  use sklearn_neighbor_query,only:neighbor_query_state
  use sklearn_neighbor_sparse_query,only:sparse_kneighbors,sparse_training_kneighbors
  use sklearn_boosting_loss,only:boosting_sum
  use sklearn_ieee_math,only:ieee_difference,ieee_product,ieee_quotient,ieee_argmax
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::label_propagation,label_spreading,self_training_classifier
  public::diffusion_affinity,diffusion_kernel_dd,diffusion_kernel_ds,diffusion_kernel_sd,diffusion_kernel_ss
  ! A callable returns exactly one owned dense or CSR affinity matrix.
  type::diffusion_affinity
    real(dp),allocatable::dense(:,:)
    type(csr_matrix),allocatable::sparse
  end type
  abstract interface
    function diffusion_kernel_dd(x,y)result(affinity)
      import dp,diffusion_affinity
      real(dp),intent(in)::x(:,:),y(:,:)
      type(diffusion_affinity)::affinity
    end function
    function diffusion_kernel_ds(x,y)result(affinity)
      import dp,csr_matrix,diffusion_affinity
      real(dp),intent(in)::x(:,:)
      type(csr_matrix),intent(in)::y
      type(diffusion_affinity)::affinity
    end function
    function diffusion_kernel_sd(x,y)result(affinity)
      import dp,csr_matrix,diffusion_affinity
      type(csr_matrix),intent(in)::x
      real(dp),intent(in)::y(:,:)
      type(diffusion_affinity)::affinity
    end function
    function diffusion_kernel_ss(x,y)result(affinity)
      import csr_matrix,diffusion_affinity
      type(csr_matrix),intent(in)::x,y
      type(diffusion_affinity)::affinity
    end function
  end interface
  type::label_diffusion
    character(16)::kernel='rbf'
    procedure(diffusion_kernel_dd),pointer,nopass::kernel_function=>null()
    procedure(diffusion_kernel_ds),pointer,nopass::kernel_dense_sparse=>null()
    procedure(diffusion_kernel_sd),pointer,nopass::kernel_sparse_dense=>null()
    procedure(diffusion_kernel_ss),pointer,nopass::sparse_kernel_function=>null()
    real(dp)::gamma=20,tol=1.e-3_dp
    integer::n_neighbors=7,n_iter_=0,n_features_in_=0
    logical::converged_=.false.
    integer,allocatable::classes_(:),transduction_(:)
    real(dp),allocatable::x_(:,:),label_distributions_(:,:)
    type(csr_matrix),allocatable,private::sparse_x_
    type(neighbor_query_state),private::query_
    integer,private::neighbors_fit_=0
  contains
    procedure,private::diffusion_proba,diffusion_proba_sparse
    generic::predict_proba=>diffusion_proba,diffusion_proba_sparse
    procedure,private::diffusion_predict,diffusion_predict_sparse
    generic::predict=>diffusion_predict,diffusion_predict_sparse
    procedure,private::diffusion_score,diffusion_score_sparse
    generic::score=>diffusion_score,diffusion_score_sparse
  end type
  type,extends(label_diffusion)::label_propagation
    integer::max_iter=1000
  contains
    procedure,private::propagation_fit,propagation_fit_sparse
    generic::fit=>propagation_fit,propagation_fit_sparse
  end type
  type,extends(label_diffusion)::label_spreading
    integer::max_iter=30
    real(dp)::alpha=.2_dp
  contains
    procedure,private::spreading_fit,spreading_fit_sparse
    generic::fit=>spreading_fit,spreading_fit_sparse
  end type
contains
  subroutine check_affinity(affinity,n,m)
    type(diffusion_affinity),intent(in)::affinity
    integer,intent(in)::n,m
    call require(allocated(affinity%dense).neqv.allocated(affinity%sparse), &
      'label diffusion callback must return exactly one dense or CSR affinity')
    if(allocated(affinity%dense))then
      call require(size(affinity%dense,1)==n.and.size(affinity%dense,2)==m, &
        'label diffusion callback affinity shape mismatch')
    else
      call affinity%sparse%validate()
      call require(affinity%sparse%n_rows==n.and.affinity%sparse%n_cols==m, &
        'label diffusion callback affinity shape mismatch')
    end if
  end subroutine
  subroutine fit_affinity(self,affinity,y,spreading,alpha,max_iter)
    class(label_diffusion),intent(inout)::self
    type(diffusion_affinity),intent(inout)::affinity
    integer,intent(in)::y(:),max_iter
    real(dp),intent(in)::alpha
    logical,intent(in)::spreading
    call check_affinity(affinity,size(y),size(y))
    if(allocated(affinity%dense))then
      call solve(self,y,spreading,alpha,max_iter,graph=affinity%dense)
    else
      call solve(self,y,spreading,alpha,max_iter,edges=affinity%sparse)
    end if
  end subroutine
  function affinity_proba(self,affinity,m)result(prob)
    class(label_diffusion),intent(in)::self
    type(diffusion_affinity),intent(in)::affinity
    integer,intent(in)::m
    real(dp),allocatable::prob(:,:)
    type(ieee_status_type)::status
    integer::i,j,k,e
    call check_affinity(affinity,size(self%label_distributions_,1),m)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    if(allocated(affinity%dense))then
      prob=diffusion_product(transpose(affinity%dense),self%label_distributions_)
    else
      allocate(prob(m,size(self%classes_)));prob=0
      ! CSC-transpose product in original CSR row/storage order, without densifying.
      do k=1,size(self%classes_)
        do i=1,affinity%sparse%n_rows
          do e=affinity%sparse%indptr(i),affinity%sparse%indptr(i+1)-1
            j=affinity%sparse%indices(e)
            prob(j,k)=ieee_difference(prob(j,k),-ieee_product(affinity%sparse%data(e),self%label_distributions_(i,k)))
          end do
        end do
      end do
    end if
    call normalize(prob,.false.);call ieee_set_status(status)
  end function
  subroutine sparse_check(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'label diffusion CSR X must be nonempty')
    call require(all(ieee_is_finite(x%data)),'label diffusion CSR data must be finite')
  end subroutine
  subroutine controls(self,y,n,p,max_iter)
    class(label_diffusion),intent(inout)::self
    integer,intent(in)::y(:),n,p,max_iter
    call require(size(y)==n,'label diffusion sample/target mismatch')
    call require(any(y/=-1),'semi-supervised fit requires at least one labeled sample')
    call require(any(self%kernel==[character(16)::'rbf','knn','callable']),'unknown semi-supervised kernel')
    call require(.not.ieee_is_nan(self%gamma).and..not.ieee_is_nan(self%tol),'invalid label diffusion controls')
    call require(self%gamma>=0.and.self%tol>=0.and.max_iter>0,'invalid label diffusion controls')
    call require(self%n_neighbors>0,'semi-supervised n_neighbors must be positive')
    if(self%kernel=='knn')call require(self%n_neighbors<=n,'invalid semi-supervised n_neighbors')
    self%classes_=unique_labels(pack(y,y/=-1));self%n_features_in_=p
  end subroutine
  function connectivity(indices,n)result(graph)
    integer,intent(in)::indices(:,:),n
    type(csr_matrix)::graph
    integer::i,k,m
    m=size(indices,1);k=size(indices,2)
    graph=csr_from_arrays(m,n,[(1+i*k,i=0,m)],reshape(transpose(indices),[m*k]),spread(1._dp,1,m*k))
  end function
  subroutine fit_dense(self,x,y,spreading,alpha,max_iter)
    class(label_diffusion),intent(inout)::self
    real(dp),intent(in)::x(:,:),alpha
    integer,intent(in)::y(:),max_iter
    logical,intent(in)::spreading
    real(dp),allocatable::graph(:,:),distances(:,:)
    integer,allocatable::indices(:,:)
    type(csr_matrix)::edges
    type(diffusion_affinity)::affinity
    call check_xy(x,size(y));call controls(self,y,size(x,1),size(x,2),max_iter)
    if(allocated(self%sparse_x_))deallocate(self%sparse_x_)
    self%x_=x
    if(self%kernel=='knn')then
      self%neighbors_fit_=self%n_neighbors
      call self%query_%fit(self%x_,'minkowski',2._dp,'auto',30,self%n_neighbors)
      call self%query_%kneighbors(self%x_,self%x_,distances,indices,self%n_neighbors)
      edges=connectivity(indices,size(x,1))
      call solve(self,y,spreading,alpha,max_iter,edges=edges)
    else if(self%kernel=='callable')then
      call require(associated(self%kernel_function),'label diffusion dense callback is unset')
      affinity=self%kernel_function(self%x_,self%x_)
      call fit_affinity(self,affinity,y,spreading,alpha,max_iter)
    else
      graph=pairwise_kernels(self%x_,self%x_,metric='rbf',gamma=self%gamma)
      call solve(self,y,spreading,alpha,max_iter,graph=graph)
    end if
  end subroutine
  subroutine fit_sparse(self,x,y,spreading,alpha,max_iter)
    class(label_diffusion),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:),max_iter
    real(dp),intent(in)::alpha
    logical,intent(in)::spreading
    real(dp),allocatable::graph(:,:),distances(:,:)
    integer,allocatable::indices(:,:)
    type(csr_matrix)::edges
    type(diffusion_affinity)::affinity
    call sparse_check(x);call controls(self,y,x%n_rows,x%n_cols,max_iter)
    if(allocated(self%x_))deallocate(self%x_)
    self%sparse_x_=x
    if(self%kernel=='knn')then
      self%neighbors_fit_=self%n_neighbors
      call sparse_training_kneighbors(self%sparse_x_,distances,indices,self%n_neighbors,'euclidean',.true.)
      edges=connectivity(indices,x%n_rows)
      call solve(self,y,spreading,alpha,max_iter,edges=edges)
    else if(self%kernel=='callable')then
      call require(associated(self%sparse_kernel_function),'label diffusion CSR callback is unset')
      affinity=self%sparse_kernel_function(self%sparse_x_,self%sparse_x_)
      call fit_affinity(self,affinity,y,spreading,alpha,max_iter)
    else
      graph=pairwise_kernels(self%sparse_x_,self%sparse_x_,metric='rbf',gamma=self%gamma)
      call solve(self,y,spreading,alpha,max_iter,graph=graph)
    end if
  end subroutine
  subroutine solve(self,y,spreading,alpha,max_iter,graph,edges)
    class(label_diffusion),intent(inout)::self
    integer,intent(in)::y(:),max_iter
    logical,intent(in)::spreading
    real(dp),intent(in)::alpha
    real(dp),optional,intent(inout)::graph(:,:)
    type(csr_matrix),optional,intent(inout)::edges
    real(dp),allocatable::fixed(:,:),previous(:,:),degree(:),diagonal(:)
    real(dp)::change,total
    type(ieee_status_type)::status
    integer::i,j,e,n,c,it
    if(self%kernel=='callable')then
      call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    end if
    n=size(y);c=size(self%classes_);allocate(degree(n),diagonal(n));degree=0;diagonal=0
    if(present(edges))then
      do i=1,n
        do e=edges%indptr(i),edges%indptr(i+1)-1
          j=edges%indices(e);degree(j)=degree(j)+edges%data(e)
          if(i==j)diagonal(i)=diagonal(i)+edges%data(e)
        end do
      end do
      if(spreading)then
        ! scipy CSR Laplacian subtracts the aggregated diagonal exactly once.
        degree=degree-diagonal
        degree=sqrt(degree);where(degree==0)degree=1
        do i=1,n
          do e=edges%indptr(i),edges%indptr(i+1)-1
            j=edges%indices(e)
            edges%data(e)=(edges%data(e)/degree(i))/degree(j)
            if(i==j)edges%data(e)=0
          end do
        end do
        ! SciPy Laplacian uses COO; conversion back to CSR sorts column indices.
        edges=spreading_edges(edges)
      else
        ! np.diag(np.array(CSR.sum(axis=0))) is a one-element divisor in 1.6.1.
        do e=1,size(edges%data);edges%data(e)=ieee_quotient(edges%data(e),degree(1));end do
      end if
    else
      if(spreading)then
        do i=1,n;graph(i,i)=0;end do
        degree=sqrt(sum(graph,dim=1));where(degree==0)degree=1
        do i=1,n
          do j=1,n;graph(i,j)=(graph(i,j)/degree(j))/degree(i);end do
        end do
      else
        degree=sum(graph,dim=1)
        do i=1,n
          do j=1,n;graph(i,j)=ieee_quotient(graph(i,j),degree(i));end do
        end do
      end if
    end if
    if(allocated(self%label_distributions_))deallocate(self%label_distributions_)
    allocate(self%label_distributions_(n,c),fixed(n,c),previous(n,c))
    self%label_distributions_=0
    do i=1,n
      if(y(i)/=-1)self%label_distributions_(i,label_index(self%classes_,y(i)))=1
    end do
    fixed=self%label_distributions_;if(spreading)fixed=(1-alpha)*fixed
    previous=0;self%converged_=.false.
    do it=0,max_iter-1
      change=boosting_sum(reshape(transpose(abs(self%label_distributions_-previous)),[n*c]))
      if(.not.ieee_is_nan(change))then
        if(change<self%tol)then
          self%converged_=.true.;exit
        end if
      end if
      previous=self%label_distributions_
      if(present(edges))then
        self%label_distributions_=edges%matmul(previous)
      else
        self%label_distributions_=diffusion_product(graph,previous)
      end if
      if(spreading)then
        self%label_distributions_=alpha*self%label_distributions_+fixed
      else
        call normalize(self%label_distributions_,.true.)
        do i=1,n
          if(y(i)/=-1)self%label_distributions_(i,:)=fixed(i,:)
        end do
      end if
    end do
    self%n_iter_=it;call normalize(self%label_distributions_,.true.)
    self%transduction_=spread(0,1,n)
    do i=1,n;self%transduction_(i)=self%classes_(ieee_argmax(self%label_distributions_(i,:)));end do
    if(self%kernel=='callable')call ieee_set_status(status)
  end subroutine
  function spreading_edges(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    integer::i,e,destination
    integer(int64)::count
    count=int(input%nnz(),int64)+input%n_rows
    do i=1,input%n_rows
      do e=input%indptr(i),input%indptr(i+1)-1
        if(input%indices(e)==i)count=count-1
      end do
    end do
    call require(count<int(huge(1),int64),'label spreading graph storage exceeds integer capacity')
    output%n_rows=input%n_rows;output%n_cols=input%n_cols
    allocate(output%indptr(input%n_rows+1),output%indices(int(count)),output%data(int(count)))
    destination=1;output%indptr(1)=1
    do i=1,input%n_rows
      do e=input%indptr(i),input%indptr(i+1)-1
        if(input%indices(e)==i)cycle
        output%indices(destination)=input%indices(e);output%data(destination)=input%data(e)
        destination=destination+1
      end do
      ! scipy COO.setdiag replaces all duplicate diagonals and inserts missing ones.
      output%indices(destination)=i;output%data(destination)=0;destination=destination+1
      output%indptr(i+1)=destination
    end do
    output=sorted_sparse(output,.true.)
  end function
  function diffusion_product(a,b)result(c)
    real(dp),intent(in)::a(:,:),b(:,:)
    real(dp)::c(size(a,1),size(b,2))
    integer::i,j
    do j=1,size(b,2)
      do i=1,size(a,1)
        c(i,j)=kernel_blas_dot(a(i,:),b(:,j),size(a,1),size(b,2),i,j)
      end do
    end do
  end function
  subroutine normalize(values,zero_to_one)
    real(dp),intent(inout)::values(:,:)
    logical,intent(in)::zero_to_one
    real(dp)::total
    integer::i,j
    do i=1,size(values,1)
      total=boosting_sum(values(i,:))
      if(zero_to_one.and..not.ieee_is_nan(total))then
        if(total==0)total=1
      end if
      do j=1,size(values,2);values(i,j)=ieee_quotient(values(i,j),total);end do
    end do
  end subroutine
  subroutine propagation_fit(self,x,y)
    class(label_propagation),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    call fit_dense(self,x,y,.false.,0._dp,self%max_iter)
  end subroutine
  subroutine propagation_fit_sparse(self,x,y)
    class(label_propagation),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    call fit_sparse(self,x,y,.false.,0._dp,self%max_iter)
  end subroutine
  subroutine spreading_fit(self,x,y)
    class(label_spreading),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    call require(.not.ieee_is_nan(self%alpha),'LabelSpreading alpha must lie in (0,1)')
    call require(self%alpha>0.and.self%alpha<1,'LabelSpreading alpha must lie in (0,1)')
    call fit_dense(self,x,y,.true.,self%alpha,self%max_iter)
  end subroutine
  subroutine spreading_fit_sparse(self,x,y)
    class(label_spreading),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    call require(.not.ieee_is_nan(self%alpha),'LabelSpreading alpha must lie in (0,1)')
    call require(self%alpha>0.and.self%alpha<1,'LabelSpreading alpha must lie in (0,1)')
    call fit_sparse(self,x,y,.true.,self%alpha,self%max_iter)
  end subroutine
  function from_indices(self,indices)result(prob)
    class(label_diffusion),intent(in)::self
    integer,intent(in)::indices(:,:)
    real(dp)::prob(size(indices,1),size(self%classes_))
    integer::i,j,k
    prob=0
    do i=1,size(indices,1)
      do k=1,size(indices,2)
        do j=1,size(prob,2)
          prob(i,j)=ieee_difference(prob(i,j),-self%label_distributions_(indices(i,k),j))
        end do
      end do
    end do
  end function
  function diffusion_proba(self,x)result(prob)
    class(label_diffusion),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::prob(:,:),w(:,:),distances(:,:)
    integer,allocatable::indices(:,:)
    type(diffusion_affinity)::affinity
    call require(allocated(self%label_distributions_),'label diffusion model is not fitted')
    call check_x(x);call require(size(x,2)==self%n_features_in_,'label diffusion feature count mismatch')
    if(self%kernel=='callable')then
      if(allocated(self%sparse_x_))then
        call require(associated(self%kernel_sparse_dense),'label diffusion CSR/dense callback is unset')
        affinity=self%kernel_sparse_dense(self%sparse_x_,x)
      else
        call require(associated(self%kernel_function),'label diffusion dense callback is unset')
        affinity=self%kernel_function(self%x_,x)
      end if
      prob=affinity_proba(self,affinity,size(x,1));return
    end if
    if(self%kernel=='knn')then
      if(allocated(self%sparse_x_))then
        call sparse_kneighbors(self%sparse_x_,x,distances,indices,self%neighbors_fit_,'euclidean')
      else
        call self%query_%kneighbors(self%x_,x,distances,indices,self%neighbors_fit_)
      end if
      prob=from_indices(self,indices)
    else
      if(allocated(self%sparse_x_))then
        w=transpose(pairwise_kernels(self%sparse_x_,x,metric='rbf',gamma=self%gamma))
      else
        w=transpose(pairwise_kernels(self%x_,x,metric='rbf',gamma=self%gamma))
      end if
      prob=diffusion_product(w,self%label_distributions_)
    end if
    call normalize(prob,.false.)
  end function
  function diffusion_proba_sparse(self,x)result(prob)
    class(label_diffusion),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::prob(:,:),w(:,:),distances(:,:)
    integer,allocatable::indices(:,:)
    type(diffusion_affinity)::affinity
    type(csr_matrix)::training
    call require(allocated(self%label_distributions_),'label diffusion model is not fitted')
    call sparse_check(x);call require(x%n_cols==self%n_features_in_,'label diffusion feature count mismatch')
    if(self%kernel=='callable')then
      if(allocated(self%sparse_x_))then
        call require(associated(self%sparse_kernel_function),'label diffusion CSR callback is unset')
        affinity=self%sparse_kernel_function(self%sparse_x_,x)
      else
        call require(associated(self%kernel_dense_sparse),'label diffusion dense/CSR callback is unset')
        affinity=self%kernel_dense_sparse(self%x_,x)
      end if
      prob=affinity_proba(self,affinity,x%n_rows);return
    end if
    if(self%kernel=='knn')then
      if(allocated(self%sparse_x_))then
        training=self%sparse_x_
        call sparse_kneighbors(training,x,distances,indices,self%neighbors_fit_,'euclidean')
      else
        call require(self%query_%fit_method()=='brute','tree label diffusion queries require dense input')
        call sparse_kneighbors(self%x_,x,distances,indices,self%neighbors_fit_,'euclidean')
      end if
      prob=from_indices(self,indices)
    else
      if(allocated(self%sparse_x_))then
        w=transpose(pairwise_kernels(self%sparse_x_,x,metric='rbf',gamma=self%gamma))
      else
        w=transpose(pairwise_kernels(self%x_,x,metric='rbf',gamma=self%gamma))
      end if
      prob=diffusion_product(w,self%label_distributions_)
    end if
    call normalize(prob,.false.)
  end function
  function diffusion_predict(self,x)result(y)
    class(label_diffusion),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer::y(size(x,1)),i
    real(dp),allocatable::prob(:,:)
    prob=self%predict_proba(x)
    do i=1,size(y);y(i)=self%classes_(ieee_argmax(prob(i,:)));end do
  end function
  function diffusion_predict_sparse(self,x)result(y)
    class(label_diffusion),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::y(x%n_rows),i
    real(dp),allocatable::prob(:,:)
    prob=self%predict_proba(x)
    do i=1,size(y);y(i)=self%classes_(ieee_argmax(prob(i,:)));end do
  end function
  real(dp)function diffusion_score(self,x,y,sample_weight)result(v)
    class(label_diffusion),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    v=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  real(dp)function diffusion_score_sparse(self,x,y,sample_weight)result(v)
    class(label_diffusion),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    v=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
end module
