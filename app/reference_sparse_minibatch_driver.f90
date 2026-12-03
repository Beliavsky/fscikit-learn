program reference_sparse_minibatch_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_minibatch_kmeans,only:mini_batch_kmeans
  implicit none
  integer::ios
  do
    call request(ios)
    if(ios<0)exit
  end do
contains
  subroutine request(ios)
    integer,intent(out)::ios
    type(mini_batch_kmeans)::model
    type(csr_matrix)::x,q,batch
    real(dp),allocatable::w(:),qw(:),xd(:,:),qd(:,:),data(:),values(:,:)
    integer,allocatable::ptr(:),col(:),labels(:)
    integer::n,p,nq,op,chunk,explicit_centers,nz,nqz,fit_storage,query_storage,i,j,step
    character(32)::prefix
    read(*,*,iostat=ios)n,p,nq,op,chunk,explicit_centers,nz,nqz,fit_storage,query_storage
    if(ios<0)return
    if(ios/=0)error stop 'invalid sparse minibatch header'
    read(*,*)model%n_clusters,model%n_init,model%max_iter,model%random_state,model%batch_size,model%init_size
    read(*,*)model%tol,model%reassignment_ratio,model%max_no_improvement,model%compute_labels,model%init
    allocate(ptr(n+1),col(nz),data(nz),w(n),qw(nq))
    read(*,*)ptr;read(*,*)col;read(*,*)data;read(*,*)w
    x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(ptr(nq+1),col(nqz),data(nqz))
    read(*,*)ptr;read(*,*)col;read(*,*)data;read(*,*)qw
    q=csr_from_arrays(nq,p,ptr,col,data)
    if(explicit_centers==1)then
      allocate(model%initial_centers(model%n_clusters,p))
      do i=1,model%n_clusters;read(*,*)model%initial_centers(i,:);end do
    end if
    if(fit_storage==0.or.fit_storage==2.or.fit_storage==3)xd=x%to_dense()
    if(query_storage==0)qd=q%to_dense()
    select case(op)
    case(2,5,6)
      if(op==5)then
        if(fit_storage==0.or.fit_storage==2)then
          call model%fit(xd,w)
        else
          call model%fit(x,w)
        end if
        call snapshot(model,'prefit_')
      end if
      step=0
      do i=1,n,chunk
        j=min(n,i+chunk-1);step=step+1
        if(fit_storage==0.or.(fit_storage==3.and.mod(step,2)==1))then
          call model%partial_fit(xd(i:j,:),w(i:j))
        else
          batch=rows(x,i,j);call model%partial_fit(batch,w(i:j))
        end if
        write(prefix,'(a,i0,a)')'step',step,'_';call snapshot(model,trim(prefix))
      end do
      if(op==6)then
        if(fit_storage==0.or.fit_storage==2)then
          call model%fit(xd,w)
        else
          call model%fit(x,w)
        end if
      end if
    case(3)
      if(fit_storage==0.or.fit_storage==2)then
        labels=model%fit_predict(xd,w)
      else
        labels=model%fit_predict(x,w)
      end if
      call vector('fit_predict',real(labels,dp))
    case(4)
      if(fit_storage==0.or.fit_storage==2)then
        values=model%fit_transform(xd,w)
      else
        values=model%fit_transform(x,w)
      end if
      call matrix('fit_transform',values)
    case default
      if(fit_storage==0.or.fit_storage==2)then
        call model%fit(xd,w)
      else
        call model%fit(x,w)
      end if
    end select
    call snapshot(model,'')
    if(query_storage==0)then
      call vector('predict',real(model%predict(qd),dp));call matrix('transform',model%transform(qd))
    else
      call vector('predict',real(model%predict(q),dp));call matrix('transform',model%transform(q))
    end if
    if(fit_storage==0.or.fit_storage==2)then
      call vector('training_score',[model%score(xd),model%score(xd,w)])
    else
      call vector('training_score',[model%score(x),model%score(x,w)])
    end if
    if(query_storage==0)then
      call vector('query_score',[model%score(qd,qw)])
    else
      call vector('query_score',[model%score(q,qw)])
    end if
    print '(a)','END'
  end subroutine
  function rows(x,first,last)result(z)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::first,last
    type(csr_matrix)::z
    integer::lo,hi
    lo=x%indptr(first);hi=x%indptr(last+1)-1
    z=csr_from_arrays(last-first+1,x%n_cols,x%indptr(first:last+1)-lo+1,x%indices(lo:hi),x%data(lo:hi))
  end function
  subroutine snapshot(model,prefix)
    type(mini_batch_kmeans),intent(in)::model
    character(*),intent(in)::prefix
    call matrix(prefix//'centers',model%cluster_centers_);call vector(prefix//'counts',model%counts_)
    call vector(prefix//'meta',[real(model%n_features_in_,dp),real(model%n_steps_,dp)])
    if(model%n_iter_>0)call vector(prefix//'n_iter',[real(model%n_iter_,dp)])
    if(allocated(model%labels_))call vector(prefix//'labels',real(model%labels_,dp))
    if(model%has_inertia_)call vector(prefix//'inertia',[model%inertia_])
  end subroutine
  subroutine matrix(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:,:)
    call vector(name,reshape(a,[size(a)]))
  end subroutine
  subroutine vector(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    write(*,'(a,1x,*(es25.17e3,1x))')name,a
  end subroutine
end program
