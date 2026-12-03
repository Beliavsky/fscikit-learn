program reference_sparse_affinity_driver
  use sklearn_cluster,only:affinity_propagation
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
    type(affinity_propagation)::model
    type(csr_matrix)::x,q
    real(dp),allocatable::xd(:,:),qd(:,:),data(:),prefs(:),sim(:,:)
    integer,allocatable::ptr(:),col(:),labels(:)
    integer::n,p,nq,nz,qz,training,query,operation,refit,np,i,qcols
    read(*,*,iostat=ios)n,p,nq,nz,qz,training,query,operation,refit,np
    if(ios<0)return
    if(ios/=0)error stop 'invalid sparse affinity input'
    read(*,*)model%damping,model%max_iter,model%convergence_iter,model%random_state
    allocate(ptr(n+1),col(nz),data(nz),prefs(np))
    read(*,*)ptr;read(*,*)col;read(*,*)data
    x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(ptr(nq+1),col(qz),data(qz))
    read(*,*)ptr;read(*,*)col;read(*,*)data
    qcols=p;if(refit==4)qcols=n
    q=csr_from_arrays(nq,qcols,ptr,col,data)
    if(np>0)then
      read(*,*)prefs;model%preference_values=prefs
    end if
    if(training==0.or.refit==1)xd=x%to_dense()
    if(query==0)qd=q%to_dense()
    if(refit==1)call model%fit(xd+20)
    if(refit==2)call model%fit(x)
    if(training==0)then
      if(operation==2)then
        labels=model%fit_predict(xd)
      else
        call model%fit(xd)
      end if
    else
      if(operation==2)then
        labels=model%fit_predict(x)
      else
        call model%fit(x)
      end if
    end if
    if(refit>=3)then
      allocate(sim(n,n));sim=-1
      do i=1,n;sim(i,i)=0;end do
      model%affinity='precomputed';call model%fit(sim)
    end if
    call matrix('affinity',model%affinity_matrix_)
    call vector('indices',real(model%cluster_centers_indices_,dp));call vector('labels',real(model%labels_,dp))
    call vector('meta',real([model%n_features_in_,model%n_iter_,merge(1,0,model%converged_)],dp))
    if(allocated(model%cluster_centers_csr_))then
      call vector('storage',[1._dp]);call vector('shape', &
        real([model%cluster_centers_csr_%n_rows,model%cluster_centers_csr_%n_cols],dp))
      call vector('ptr',real(model%cluster_centers_csr_%indptr,dp))
      call vector('col',real(model%cluster_centers_csr_%indices,dp));call vector('data',model%cluster_centers_csr_%data)
    else
      call vector('storage',[0._dp]);call matrix('centers',model%cluster_centers_)
    end if
    if(query==0)then
      call vector('predict',real(model%predict(qd),dp))
    else
      call vector('predict',real(model%predict(q),dp))
    end if
    if(allocated(labels))call vector('fit_predict',real(labels,dp))
    print '(a)','END'
  end subroutine
  subroutine matrix(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:,:)
    call vector(name,reshape(a,[size(a)]))
  end subroutine
  subroutine vector(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    write(*,'(a,1x,*(es25.16e3,1x))')name,a
  end subroutine
end program
