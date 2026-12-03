program reference_sparse_bisecting_driver
  use sklearn_bisecting_kmeans,only:bisecting_kmeans
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  integer::ios
  do
    call request(ios)
    if(ios<0)exit
  end do
contains
  subroutine request(ios)
    integer,intent(out)::ios
    type(bisecting_kmeans)::model
    type(csr_matrix)::x,q
    real(dp),allocatable::xd(:,:),qd(:,:),weights(:),qw(:),data(:),transformed(:,:)
    integer,allocatable::ptr(:),col(:),fitted_labels(:)
    integer::n,p,nq,nz,qz,fit_storage,query_storage,operation,refit
    read(*,*,iostat=ios)n,p,nq,nz,qz,fit_storage,query_storage,operation,refit
    if(ios<0)return
    if(ios/=0)error stop 'invalid bisecting input'
    read(*,*)model%n_clusters,model%n_init,model%max_iter,model%random_state,model%tol
    read(*,*)model%init,model%bisecting_strategy,model%algorithm
    allocate(ptr(n+1),col(nz),data(nz),weights(n),qw(nq))
    read(*,*)ptr;read(*,*)col;read(*,*)data;read(*,*)weights
    x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(ptr(nq+1),col(qz),data(qz))
    read(*,*)ptr;read(*,*)col;read(*,*)data;read(*,*)qw
    q=csr_from_arrays(nq,p,ptr,col,data)
    if(fit_storage==0.or.refit==1)xd=x%to_dense()
    if(query_storage==0)qd=q%to_dense()
    if(refit==1)call model%fit(xd+100,weights)
    if(refit==2)call model%fit(x,weights)
    if(fit_storage==0)then
      select case(operation)
      case(2);fitted_labels=model%fit_predict(xd,weights)
      case(3);transformed=model%fit_transform(xd,weights)
      case default;call model%fit(xd,weights)
      end select
    else
      select case(operation)
      case(2);fitted_labels=model%fit_predict(x,weights)
      case(3);transformed=model%fit_transform(x,weights)
      case default;call model%fit(x,weights)
      end select
    end if
    call matrix('centers',model%cluster_centers_);call vector('labels',real(model%labels_,dp))
    call vector('inertia',[model%inertia_])
    if(query_storage==0)then
      call vector('predict',real(model%predict(qd),dp));call matrix('transform',model%transform(qd))
      call vector('query_score',[model%score(qd,qw)])
    else
      call vector('predict',real(model%predict(q),dp));call matrix('transform',model%transform(q))
      call vector('query_score',[model%score(q,qw)])
    end if
    if(fit_storage==0)then
      call vector('train_predict',real(model%predict(xd),dp))
      call vector('train_score',[model%score(xd),model%score(xd,weights)])
    else
      call vector('train_predict',real(model%predict(x),dp))
      call vector('train_score',[model%score(x),model%score(x,weights)])
    end if
    call matrix('tree_centers',model%tree_centers_);call matrix('children',real(model%children_,dp))
    call vector('tree_labels',real(model%tree_leaf_labels_,dp));call vector('tree_counts',real(model%tree_sample_counts_,dp))
    call vector('tree_scores',model%tree_scores_);call vector('meta',real([model%n_features_in_,model%node_count_],dp))
    if(allocated(fitted_labels))call vector('fit_predict',real(fitted_labels,dp))
    if(allocated(transformed))call matrix('fit_transform',transformed)
    print '(a)','END'
  end subroutine
  subroutine matrix(name,a)
    character(*), intent(in) :: name
    real(dp), intent(in) :: a(:,:)
    call vector(name,reshape(a,[size(a)]))
  end subroutine
  subroutine vector(name,a)
    character(*), intent(in) :: name
    real(dp), intent(in) :: a(:)
    write(*,'(a,1x,*(es25.16e3,1x))') name,a
  end subroutine
end program
