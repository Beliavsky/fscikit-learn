! sklearn 1.6.1 manifold/_spectral_embedding.py; see THIRD_PARTY_NOTICES.md.
module sklearn_spectral
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_common
  use sklearn_shift_invert,only:dense_shift_invert
  use sklearn_lobpcg,only:lobpcg_standard
  use sklearn_model_distances, only: pairwise_distances
  use sklearn_metrics, only: rbf_kernel
  use sklearn_feature_storage,only:composition_matrix,composition_validate
  use sklearn_sparse,only:csr_matrix
  use sklearn_neighbor_functions,only:kneighbors_graph
  use sklearn_kernel_dispatch,only:pairwise_kernels
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_ieee_math,only:ieee_product,ieee_total,ieee_difference,ieee_quotient
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  implicit none
  private
  public :: spectral_embedding,spectral_affinity_matrix,spectral_eigenvectors
  public :: spectral_discretize,spectral_vectors_from_affinity
  abstract interface
    function embedding_affinity_callback(x)result(graph)
      import composition_matrix
      type(composition_matrix),intent(in)::x
      type(composition_matrix)::graph
    end function
  end interface
  type :: spectral_embedding
    integer :: n_components=2,n_neighbors=0,n_neighbors_=0,n_connected_components_=0
    integer :: n_features_in_=0
    real(dp) :: gamma=-1,gamma_=0
    character(32) :: affinity='nearest_neighbors'
    real(dp), allocatable :: affinity_matrix_(:,:),embedding_(:,:)
    real(dp)::eigen_tol=-1
    integer::random_state=0,eigen_info_=0
    character(16)::eigen_solver='dense',eigen_solver_used_=''
    procedure(embedding_affinity_callback),pointer,nopass::affinity_function=>null()
  contains
    procedure :: fit_dense=>embedding_fit,fit_csr=>embedding_fit_csr
    procedure,private::fit_csc
    generic :: fit=>fit_dense,fit_csr,fit_csc
    procedure :: fit_transform_dense=>embedding_fit_transform,fit_transform_csr=>embedding_fit_transform_csr
    procedure,private::fit_transform_csc
    generic :: fit_transform=>fit_transform_dense,fit_transform_csr,fit_transform_csc
  end type
  interface spectral_embedding
    module procedure spectral_embedding_dense_function,spectral_embedding_sparse_function
    module procedure spectral_embedding_dense_stream,spectral_embedding_sparse_stream
    module procedure spectral_embedding_csc_function,spectral_embedding_csc_stream
  end interface
  interface spectral_affinity_matrix
    module procedure affinity_dense,affinity_csr,affinity_dense_controls,affinity_csr_controls
  end interface
contains
  function spectral_embedding_dense_function(adjacency,n_components,norm_laplacian,drop_first,eigen_solver,random_state,eigen_tol) result(embedding)
    real(dp),intent(in)::adjacency(:,:)
    integer,optional,intent(in)::n_components,random_state
    character(*),optional,intent(in)::eigen_solver
    real(dp),optional,intent(in)::eigen_tol
    logical,optional,intent(in)::norm_laplacian,drop_first
    real(dp),allocatable::embedding(:,:)
    integer::count,connected
    logical::normalized,drop
    if(present(eigen_solver))then
      if(eigen_solver/='dense')then
        ! Source functional dense Laplacians discard self-loops, including
        ! nonfinite diagonal entries, before checking the eigenproblem.
        call require(size(adjacency,1)>0.and.size(adjacency,2)>0,'spectral adjacency must be nonempty')
      else
        call check_x(adjacency)
      end if
    else
      call check_x(adjacency)
    end if
    count=8;if(present(n_components))count=n_components
    normalized=.true.;if(present(norm_laplacian))normalized=norm_laplacian
    drop=.true.;if(present(drop_first))drop=drop_first
    embedding=spectral_vectors_from_affinity(adjacency,count,drop,connected,.false.,normalized,eigen_solver,random_state,eigen_tol)
  end function
  function spectral_embedding_sparse_function(adjacency,n_components,norm_laplacian,drop_first,eigen_solver,random_state,eigen_tol) result(embedding)
    type(csr_matrix),intent(in)::adjacency
    integer,optional,intent(in)::n_components,random_state
    character(*),optional,intent(in)::eigen_solver
    real(dp),optional,intent(in)::eigen_tol
    logical,optional,intent(in)::norm_laplacian,drop_first
    real(dp),allocatable::embedding(:,:),dense(:,:)
    integer::count,connected
    logical::normalized,drop
    call adjacency%validate();dense=adjacency%to_dense();call check_x(dense)
    count=8;if(present(n_components))count=n_components
    normalized=.true.;if(present(norm_laplacian))normalized=norm_laplacian
    drop=.true.;if(present(drop_first))drop=drop_first
    embedding=spectral_vectors_from_affinity(dense,count,drop,connected,.true.,normalized,eigen_solver,random_state,eigen_tol)
  end function
  function spectral_embedding_dense_stream(adjacency,random_state,n_components,norm_laplacian,drop_first,eigen_solver,eigen_tol) result(embedding)
    real(dp),intent(in)::adjacency(:,:)
    integer,optional,intent(in)::n_components
    type(legacy_random_state),intent(inout)::random_state
    character(*),optional,intent(in)::eigen_solver
    real(dp),optional,intent(in)::eigen_tol
    logical,optional,intent(in)::norm_laplacian,drop_first
    real(dp),allocatable::embedding(:,:)
    integer::count,connected
    logical::normalized,drop
    if(present(eigen_solver))then
      if(eigen_solver/='dense')then
        ! Source functional dense Laplacians discard self-loops, including
        ! nonfinite diagonal entries, before checking the eigenproblem.
        call require(size(adjacency,1)>0.and.size(adjacency,2)>0,'spectral adjacency must be nonempty')
      else
        call check_x(adjacency)
      end if
    else
      call check_x(adjacency)
    end if
    count=8;if(present(n_components))count=n_components
    normalized=.true.;if(present(norm_laplacian))normalized=norm_laplacian
    drop=.true.;if(present(drop_first))drop=drop_first
    embedding=spectral_vectors_from_affinity(adjacency,count,drop,connected,.false.,normalized,eigen_solver=eigen_solver,eigen_tol=eigen_tol,rng=random_state)
  end function
  function spectral_embedding_sparse_stream(adjacency,random_state,n_components,norm_laplacian,drop_first,eigen_solver,eigen_tol) result(embedding)
    type(csr_matrix),intent(in)::adjacency
    integer,optional,intent(in)::n_components
    type(legacy_random_state),intent(inout)::random_state
    character(*),optional,intent(in)::eigen_solver
    real(dp),optional,intent(in)::eigen_tol
    logical,optional,intent(in)::norm_laplacian,drop_first
    real(dp),allocatable::embedding(:,:),dense(:,:)
    integer::count,connected
    logical::normalized,drop
    call adjacency%validate();dense=adjacency%to_dense();call check_x(dense)
    count=8;if(present(n_components))count=n_components
    normalized=.true.;if(present(norm_laplacian))normalized=norm_laplacian
    drop=.true.;if(present(drop_first))drop=drop_first
    embedding=spectral_vectors_from_affinity(dense,count,drop,connected,.true.,normalized,eigen_solver=eigen_solver,eigen_tol=eigen_tol,rng=random_state)
  end function
  function spectral_discretize(vectors,random_state,n_iter_max,max_svd_restarts,rng)result(labels)
    ! sklearn.cluster._spectral.discretize (BSD-3-Clause).
    real(dp),intent(in)::vectors(:,:)
    integer,optional,intent(in)::random_state,n_iter_max,max_svd_restarts
    type(legacy_random_state),optional,intent(inout)::rng
    integer::labels(size(vectors,1))
    type(legacy_random_state)::state
    real(dp),allocatable::work(:,:),rotation(:,:),projected(:,:),cross(:,:),s(:),u(:,:),v(:,:),c(:)
    real(dp),allocatable::candidate(:),best(:)
    real(dp)::norm,objective,last_objective,best_norm
    integer::n,k,i,j,l,iteration,limit,restarts,max_restarts,seed
    logical::converged
    call check_x(vectors);n=size(vectors,1);k=size(vectors,2)
    call require(.not.(present(rng).and.present(random_state)),'discretize accepts a seed or RNG state, not both')
    if(present(rng))then
      state=rng
    else
      seed=0;if(present(random_state))seed=random_state
      call state%seed(seed)
    end if
    limit=20;if(present(n_iter_max))limit=n_iter_max
    max_restarts=30;if(present(max_svd_restarts))max_restarts=max_svd_restarts
    call require(max_restarts>0,'discretize SVD did not converge')
    work=vectors
    do j=1,k
      norm=sqrt(ieee_total([(ieee_product(work(i,j),work(i,j)),i=1,n)]))
      call require(norm>0,'discretize requires nonzero column norms')
      work(:,j)=(work(:,j)/norm)*sqrt(real(n,dp))
      if(work(1,j)/=0)work(:,j)=-work(:,j)*sign(1._dp,work(1,j))
    end do
    do i=1,n
      norm=sqrt(sum(work(i,:)**2))
      call require(norm>0,'discretize requires nonzero row norms')
      work(i,:)=work(i,:)/norm
    end do
    allocate(rotation(k,k),cross(k,k),s(k),u(k,k),v(k,k),c(n),candidate(k),best(k))
    restarts=0
    do while(restarts<max_restarts)
      rotation=0;rotation(:,1)=work(state%integer_index(n),:);c=0
      do j=2,k
        c=c+abs(matmul(work,rotation(:,j-1)))
        rotation(:,j)=work(minloc(c,dim=1),:)
      end do
      last_objective=0;iteration=0
      do
        iteration=iteration+1;projected=matmul(work,rotation)
        labels=maxloc(projected,dim=2)-1
        cross=0
        do i=1,n
          cross(labels(i)+1,:)=cross(labels(i)+1,:)+work(i,:)
        end do
        call dense_svd_status(cross,s,u,v,converged)
        if(.not.converged)then
          restarts=restarts+1;exit
        end if
        objective=2*(n-sum(s))
        if(abs(objective-last_objective)<epsilon(1._dp).or.iteration>limit)then
          if(present(rng))rng=state
          return
        end if
        ! Complete zero left-singular columns for an orthogonal Procrustes
        ! rotation. dense_svd intentionally returns zero columns in that case.
        do j=1,k
          if(sum(u(:,j)**2)>.5_dp)cycle
          best_norm=-1
          do i=1,k
            candidate=0;candidate(i)=1
            do l=1,k
              if(l==j)cycle
              candidate=candidate-u(:,l)*dot_product(u(:,l),candidate)
            end do
            norm=sum(candidate**2)
            if(norm>best_norm)then
              best=candidate;best_norm=norm
            end if
          end do
          call require(best_norm>epsilon(1._dp),'discretize singular-vector completion failed')
          u(:,j)=best/sqrt(best_norm)
        end do
        last_objective=objective;rotation=matmul(v,transpose(u))
      end do
    end do
    call require(.false.,'discretize SVD did not converge')
  end function

  function affinity_dense(x,affinity,gamma,n_neighbors)result(a)
    real(dp),intent(in)::x(:,:),gamma
    character(*),intent(in)::affinity
    integer,intent(in)::n_neighbors
    real(dp),allocatable::a(:,:)
    a=affinity_dense_controls(x,affinity,gamma,n_neighbors,3._dp,1._dp)
  end function
  function affinity_csr(x,affinity,gamma,n_neighbors)result(a)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::gamma
    character(*),intent(in)::affinity
    integer,intent(in)::n_neighbors
    real(dp),allocatable::a(:,:)
    a=affinity_csr_controls(x,affinity,gamma,n_neighbors,3._dp,1._dp)
  end function
  function affinity_dense_controls(x,affinity,gamma,n_neighbors,degree,coef0)result(a)
    real(dp),intent(in)::x(:,:),gamma,degree,coef0
    character(*),intent(in)::affinity
    integer,intent(in)::n_neighbors
    real(dp),allocatable::a(:,:)
    type(csr_matrix)::graph
    integer::n
    call check_x(x);n=size(x,1)
    select case(affinity)
    case('nearest_neighbors','precomputed_nearest_neighbors')
      call require(n_neighbors>=1.and.n_neighbors<=n,'invalid spectral n_neighbors')
      if(affinity=='nearest_neighbors')then
        graph=kneighbors_graph(x,n_neighbors,include_self=.true.)
      else
        graph=kneighbors_graph(x,n_neighbors,metric='precomputed',include_self=.true.)
      end if
      a=graph%to_dense();a=.5_dp*(a+transpose(a))
    case('precomputed')
      call require(size(x,2)==n,'spectral affinity must be square');a=x
    case default
      a=pairwise_kernels(x,metric=affinity,gamma=gamma,degree=degree,coef0=coef0,filter_params=.true.)
    end select
  end function
  function affinity_csr_controls(x,affinity,gamma,n_neighbors,degree,coef0)result(a)
    type(csr_matrix),intent(in)::x
    character(*),intent(in)::affinity
    real(dp),intent(in)::gamma,degree,coef0
    integer,intent(in)::n_neighbors
    real(dp),allocatable::a(:,:)
    type(csr_matrix)::graph
    call x%validate()
    call require(x%n_rows>=2.and.x%n_cols>0,'spectral sparse input must have at least two rows and one feature')
    call require(all(ieee_is_finite(x%data)),'spectral sparse input must be finite')
    select case(affinity)
    case('nearest_neighbors','precomputed_nearest_neighbors')
      call require(n_neighbors>=1.and.n_neighbors<=x%n_rows,'invalid spectral n_neighbors')
      if(affinity=='nearest_neighbors')then
        graph=kneighbors_graph(x,n_neighbors,include_self=.true.)
      else
        graph=kneighbors_graph(x,n_neighbors,metric='precomputed',include_self=.true.)
      end if
      a=graph%to_dense();a=.5_dp*(a+transpose(a))
    case('precomputed')
      call require(x%n_rows==x%n_cols,'spectral affinity must be square');a=x%to_dense()
    case default
      a=pairwise_kernels(x,metric=affinity,gamma=gamma,degree=degree,coef0=coef0,filter_params=.true.)
    end select
  end function
  function spectral_eigenvectors(a,n_components,drop_first,n_connected)result(z)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::n_components
    logical,intent(in)::drop_first
    integer,intent(out)::n_connected
    real(dp),allocatable::z(:,:)
    z=spectral_vectors_from_affinity(a,n_components,drop_first,n_connected,.false.)
  end function
  function spectral_vectors_from_affinity(a,n_components,drop_first,n_connected,source_sparse,norm_laplacian,eigen_solver,random_state,eigen_tol,solver_used,solver_info,rng) result(z)
    real(dp), intent(in) :: a(:,:)
    integer, intent(in) :: n_components
    logical, intent(in) :: drop_first,source_sparse
    logical,optional,intent(in)::norm_laplacian
    character(*),optional,intent(in)::eigen_solver
    integer,optional,intent(in)::random_state
    real(dp),optional,intent(in)::eigen_tol
    character(*),optional,intent(out)::solver_used
    integer,optional,intent(out)::solver_info
    type(legacy_random_state),optional,intent(inout)::rng
    integer, intent(out) :: n_connected
    real(dp), allocatable :: z(:,:),initial(:),eigenvalues(:),eigenvectors(:,:),block(:,:),residuals(:)
    real(dp)::initial_diagonal(size(a,1)),tol
    logical::isolated(size(a,1))
    type(legacy_random_state)::state
    character(16)::solver,requested
    integer::seed,info,factor_info,iterations,ii,jj
    character(96)::message
    real(dp) :: lap(size(a,1),size(a,1)),degree(size(a,1)),values(size(a,1)),v(size(a,1),size(a,1))
    logical :: visited(size(a,1))
    integer :: n,i,j,first,queue(size(a,1)),head,tail,k,c
    integer,allocatable::selected(:),order(:)
    real(dp)::difference,tolerance
    logical::symmetric,normalized
    real(dp)::adj(size(a,1),size(a,2))
    normalized=.true.;if(present(norm_laplacian))normalized=norm_laplacian
    solver='dense';if(present(eigen_solver))solver=eigen_solver
    call require(any(solver==[character(16)::'dense','arpack','lobpcg']),'unsupported spectral eigen_solver')
    requested=solver;seed=0;if(present(random_state))seed=random_state
    call require(seed>=0,'spectral random_state must be nonnegative')
    tol=-1;if(present(eigen_tol))tol=eigen_tol
    call require(ieee_is_finite(tol),'spectral eigen_tol must be finite')
    call require(tol>=0.or.tol==-1,'spectral eigen_tol must be nonnegative or -1 for auto')
    info=0
    call require(.not.(present(rng).and.present(random_state)),'spectral solver accepts a seed or RNG state, not both')
    if(present(rng))then
      state=rng
    else
      call state%seed(seed)
    end if
    n=size(a,1); first=1
    if(drop_first) first=2
    call require(n_components>0,'invalid spectral n_components')
    if(source_sparse.and.solver/='lobpcg')call require(n_components<n-first+1, &
      'sparse spectral ARPACK cannot select n_components >= n_samples')
    c=min(n_components,n);if(drop_first.and.c<n)c=c+1
    call require(size(a,2)==n,'spectral affinity must be square')
    adj=a;symmetric=.true.
    do j=1,n
      do i=1,n
        if(ieee_is_nan(a(i,j)).or.ieee_is_nan(a(j,i)))then
          symmetric=.false.;cycle
        end if
        if(a(i,j)==a(j,i))cycle
        difference=abs(ieee_difference(a(i,j),a(j,i)))
        tolerance=1.e-10_dp
        if(.not.source_sparse)tolerance=tolerance+1.e-5_dp*abs(a(j,i))
        if(ieee_is_nan(difference))then
          symmetric=.false.
        else if(source_sparse.and.difference>=tolerance)then
          symmetric=.false.
        else if(.not.source_sparse.and.difference>tolerance)then
          symmetric=.false.
        end if
      end do
    end do
    if(.not.symmetric)then
      do j=1,n
        do i=1,n
          adj(i,j)=ieee_product(.5_dp,ieee_difference(a(i,j),-a(j,i)))
        end do
      end do
    end if
    lap=-adj
    do i=1,n
      lap(i,i)=0
      degree(i)=-ieee_total(lap(i,:))
      if(requested/='dense')then
        if(source_sparse)then
          degree(i)=ieee_difference(ieee_total(adj(:,i)),adj(i,i))
        else
          degree(i)=-ieee_total(lap(:,i))
        end if
      end if
    end do
    call require(.not.any(ieee_is_nan(degree)),'spectral graph degrees must be real')
    if(normalized)then
      call require(all(degree>=0),'spectral graph has negative degrees')
      isolated=degree==0
      degree=sqrt(degree);where(degree==0)degree=1
      initial_diagonal=degree
      do j=1,n
        do i=1,n
          if(requested/='dense'.and..not.source_sparse)then
            lap(i,j)=ieee_quotient(ieee_quotient(lap(i,j),degree(j)),degree(i))
          else
            lap(i,j)=ieee_quotient(ieee_quotient(lap(i,j),degree(i)),degree(j))
          end if
        end do
      end do
      ! Source default ARPACK's _set_diag sets one even on isolated vertices.
      do i=1,n
        lap(i,i)=1
        if(requested=='lobpcg'.and.n<5*c+1.and.isolated(i))lap(i,i)=0
      end do
    else
      ! Unnormalized graph Laplacian: D-A, with adjacency self-loops ignored.
      do i=1,n
        lap(i,i)=degree(i)
      end do
      initial_diagonal=degree;degree=1
    end if
    call check_x(lap)
    if(solver=='arpack')then
      allocate(initial(n))
      do i=1,n
        initial(i)=2*state%uniform()-1
      end do
      if(c<n)then
        call dense_shift_invert(-lap,c,initial,1._dp,max(tol,0._dp),eigenvalues,eigenvectors,info,factor_info)
        if(info/=0.or.factor_info/=0)then
          ! Dense SciPy LU propagates a nonfinite-solve ValueError; sparse
          ! SuperLU raises RuntimeError, which Source catches for LOBPCG.
          if(.not.source_sparse.and.(factor_info/=0.or.info==-9998)) &
            call require(.false.,'spectral dense shift inversion produced nonfinite solve')
          solver='lobpcg'
        end if
      end if
    end if
    if(solver=='lobpcg')then
      if(n<5*c+1)then
        ! Source short-circuits LOBPCG to dense eigh for small blocks.
        do jj=1,n
          do ii=1,jj-1
            lap(ii,jj)=lap(jj,ii)
          end do
        end do
        call symmetric_eigen(lap,values,v)
        z=v(:,n-first+1:n-c+1:-1)/spread(degree,2,c-first+1);info=0
        solver='dense'
      else
        allocate(block(n,c+1))
        do ii=1,n
          do jj=1,c+1
            block(ii,jj)=state%normal()
          end do
        end do
        block(:,1)=initial_diagonal
        call lobpcg_standard(lap,block,eigenvalues,eigenvectors,tol,2000,info,residuals,iterations)
        write(message,'(A,I0)')'spectral LOBPCG failed with info=',info
        call require(info>=0,trim(message))
        ! sklearn 1.6.1 rejects the one-vector iterative LOBPCG result,
        ! after solving the enlarged starting block (small dense shortcuts differ).
        call require(c/=1,'spectral iterative LOBPCG rejects a single embedding vector')
        z=eigenvectors(:,first:c)/spread(degree,2,c-first+1)
      end if
    else if(solver=='arpack'.and.c<n)then
      z=eigenvectors(:,c-first+1:1:-1)/spread(degree,2,c-first+1)
    else
      if(solver=='arpack')solver='dense'
      call symmetric_eigen(-lap,values,v)
      ! Shift-invert ARPACK selects values nearest sigma=1 before ordering them.
      order=argsort(abs(values-1._dp));selected=order(:c)
      order=argsort(-values(selected));selected=selected(order)
      z=v(:,selected(first:c))/spread(degree,2,c-first+1)
    end if
    if(present(solver_used))solver_used=solver
    if(present(solver_info))solver_info=info
    do j=1,size(z,2)
      i=maxloc(abs(z(:,j)),dim=1)
      if(z(i,j)<0) z(:,j)=-z(:,j)
    end do
    visited=.false.; n_connected=0
    do i=1,n
      if(visited(i)) cycle
      n_connected=n_connected+1; head=1; tail=1; queue(1)=i; visited(i)=.true.
      do while(head<=tail)
        k=queue(head); head=head+1
        do j=1,n
          if(visited(j).or.adj(k,j)==0) cycle
          tail=tail+1; queue(tail)=j; visited(j)=.true.
        end do
      end do
    end do
    if(present(rng))rng=state
  end function
  subroutine embedding_controls(self,borrowed)
    class(spectral_embedding),intent(in)::self
    logical,intent(in)::borrowed
    if(.not.borrowed)call require(self%random_state>=0,'spectral random_state must be nonnegative')
    call require(any(self%eigen_solver==[character(16)::'dense','arpack','lobpcg']),'unsupported spectral eigen_solver')
    call require(ieee_is_finite(self%eigen_tol),'spectral eigen_tol must be finite')
    call require(self%eigen_tol>=0.or.self%eigen_tol==-1,'spectral eigen_tol must be nonnegative or -1 for auto')
    call require(associated(self%affinity_function).or.any(self%affinity==[character(32)::'rbf','nearest_neighbors','precomputed', &
      'precomputed_nearest_neighbors']),'unknown spectral embedding affinity')
    call require(self%n_components>0.and.self%n_neighbors>=0,'invalid spectral embedding component/neighbor controls')
    call require(ieee_is_finite(self%gamma),'spectral gamma must be finite')
    call require(self%gamma>=0.or.self%gamma==-1,'spectral gamma must be nonnegative or -1 for None')
  end subroutine
  subroutine embedding_solve(self,source_sparse,random_state)
    class(spectral_embedding),intent(inout)::self
    logical,intent(in)::source_sparse
    type(legacy_random_state),optional,intent(inout)::random_state
    if(present(random_state))then
      self%embedding_=spectral_vectors_from_affinity(self%affinity_matrix_,self%n_components,.true., &
        self%n_connected_components_,source_sparse,eigen_solver=self%eigen_solver,eigen_tol=self%eigen_tol, &
        solver_used=self%eigen_solver_used_,solver_info=self%eigen_info_,rng=random_state)
    else
      self%embedding_=spectral_vectors_from_affinity(self%affinity_matrix_,self%n_components,.true., &
        self%n_connected_components_,source_sparse,eigen_solver=self%eigen_solver,random_state=self%random_state, &
        eigen_tol=self%eigen_tol,solver_used=self%eigen_solver_used_,solver_info=self%eigen_info_)
    end if
  end subroutine
  subroutine embedding_fit(self,x,random_state)
    class(spectral_embedding), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    type(composition_matrix)::input
    call embedding_controls(self,present(random_state))
    call check_x(x);self%n_features_in_=size(x,2)
    call require(size(x,1)>=2,'spectral embedding requires at least two samples')
    if(associated(self%affinity_function))then
      input%dense=x;call embedding_fit_callback(self,input,random_state);return
    end if
    self%gamma_=self%gamma
    if(self%affinity=='precomputed_nearest_neighbors') &
      call require(self%n_neighbors>0,'precomputed nearest neighbors requires an explicit neighbor count')
    if(self%gamma==-1) self%gamma_=1._dp/size(x,2)
    self%n_neighbors_=self%n_neighbors
    if(self%n_neighbors==0) self%n_neighbors_=max(1,size(x,1)/10)
    self%affinity_matrix_=spectral_affinity_matrix(x,self%affinity,self%gamma_,self%n_neighbors_)
    call embedding_solve(self,any(self%affinity==[character(32)::'nearest_neighbors','precomputed_nearest_neighbors']),random_state)
  end subroutine
  subroutine embedding_fit_csr(self,x,random_state)
    class(spectral_embedding),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    type(composition_matrix)::input
    call embedding_controls(self,present(random_state))
    call x%validate();self%n_features_in_=x%n_cols
    if(associated(self%affinity_function))then
      call require(x%n_rows>=2.and.x%n_cols>0,'spectral sparse input must have at least two rows and one feature')
      call require(all(ieee_is_finite(x%data)),'spectral sparse input must be finite')
      input%sparse=x;call embedding_fit_callback(self,input,random_state);return
    end if
    if(self%affinity=='nearest_neighbors')self%affinity='rbf'
    self%gamma_=self%gamma
    if(self%gamma==-1)self%gamma_=1._dp/max(1,x%n_cols)
    self%n_neighbors_=self%n_neighbors
    if(self%affinity=='precomputed_nearest_neighbors') &
      call require(self%n_neighbors>0,'precomputed nearest neighbors requires an explicit neighbor count')
    self%affinity_matrix_=spectral_affinity_matrix(x,self%affinity,self%gamma_,self%n_neighbors_)
    call embedding_solve(self,any(self%affinity==[character(32)::'precomputed','precomputed_nearest_neighbors']),random_state)
  end subroutine
  subroutine embedding_fit_callback(self,input,random_state)
    class(spectral_embedding),intent(inout)::self
    type(composition_matrix),intent(in)::input
    type(legacy_random_state),optional,intent(inout)::random_state
    type(composition_matrix)::graph
    graph=self%affinity_function(input)
    call composition_validate(graph)
    call require(graph%n_rows()>0.and.graph%n_cols()>0,'spectral callback affinity must be nonempty')
    self%affinity_matrix_=graph%to_dense()
    call embedding_solve(self,allocated(graph%sparse),random_state)
  end subroutine
  function embedding_fit_transform(self,x,random_state) result(z)
    class(spectral_embedding), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: z(:,:)
    call self%fit(x,random_state); z=self%embedding_
  end function
  function embedding_fit_transform_csr(self,x,random_state)result(z)
    class(spectral_embedding),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable::z(:,:)
    call self%fit(x,random_state);z=self%embedding_
  end function
  subroutine fit_csc(self,x,random_state)
    class(spectral_embedding),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    call self%fit(csr_from_csc(x),random_state)
  end subroutine
  function fit_transform_csc(self,x,random_state)result(z)
    class(spectral_embedding),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable::z(:,:)
    z=self%fit_transform(csr_from_csc(x),random_state)
  end function
  function spectral_embedding_csc_function(adjacency,n_components,norm_laplacian,drop_first,eigen_solver,random_state,eigen_tol)result(z)
    type(csc_matrix),intent(in)::adjacency
    integer,optional,intent(in)::n_components
    logical,optional,intent(in)::norm_laplacian,drop_first
    character(*),optional,intent(in)::eigen_solver
    real(dp),optional,intent(in)::eigen_tol
    real(dp),allocatable::z(:,:)
    integer,optional,intent(in)::random_state
    z=spectral_embedding(csr_from_csc(adjacency),n_components=n_components,norm_laplacian=norm_laplacian,drop_first=drop_first,eigen_solver=eigen_solver,random_state=random_state,eigen_tol=eigen_tol)
  end function
  function spectral_embedding_csc_stream(adjacency,random_state,n_components,norm_laplacian,drop_first,eigen_solver,eigen_tol)result(z)
    type(csc_matrix),intent(in)::adjacency
    integer,optional,intent(in)::n_components
    logical,optional,intent(in)::norm_laplacian,drop_first
    character(*),optional,intent(in)::eigen_solver
    real(dp),optional,intent(in)::eigen_tol
    real(dp),allocatable::z(:,:)
    type(legacy_random_state),intent(inout)::random_state
    z=spectral_embedding(csr_from_csc(adjacency),n_components=n_components,norm_laplacian=norm_laplacian,drop_first=drop_first,eigen_solver=eigen_solver,random_state=random_state,eigen_tol=eigen_tol)
  end function
end module
