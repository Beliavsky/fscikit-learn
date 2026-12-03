program reference_sparse_birch_driver
  use sklearn_cluster,only:birch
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
    type(birch)::model
    type(csr_matrix)::x,q,part
    real(dp),allocatable::xd(:,:),qd(:,:),data(:),transformed(:,:)
    integer,allocatable::ptr(:),col(:),fitted_labels(:)
    integer::n,p,nq,nz,qz,training,query,operation,batch,global,compute,refit,i,last,step
    read(*,*,iostat=ios)n,p,nq,nz,qz,training,query,operation,batch,global,compute,refit
    if(ios<0)return
    if(ios/=0)error stop 'invalid birch input'
    read(*,*)model%threshold,model%branching_factor,model%n_clusters
    model%compute_labels=compute==1
    allocate(ptr(n+1),col(nz),data(nz))
    read(*,*)ptr;read(*,*)col;read(*,*)data
    x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(ptr(nq+1),col(qz),data(qz))
    read(*,*)ptr;read(*,*)col;read(*,*)data
    q=csr_from_arrays(nq,p,ptr,col,data)
    if(training/=1.or.refit>=1)xd=x%to_dense()
    if(query==0)qd=q%to_dense()
    if(refit>=1)then
      if(refit==2)model%compute_labels=.true.
      call model%fit(xd+20);model%compute_labels=compute==1
    end if
    if(operation>=4)then
      step=0
      do i=1,n,batch
        last=min(n,i+batch-1);step=step+1
        if(operation==5)model%compute_labels=step==1
        if(training==0.or.(training==2.and.mod(step,2)==0))then
          call model%partial_fit(xd(i:last,:))
        else
          part=rows(x,i,last);call model%partial_fit(part)
        end if
      end do
    else if(training==0)then
      select case(operation)
      case(2);fitted_labels=model%fit_predict(xd)
      case(3);transformed=model%fit_transform(xd)
      case default;call model%fit(xd)
      end select
    else
      select case(operation)
      case(2);fitted_labels=model%fit_predict(x)
      case(3);transformed=model%fit_transform(x)
      case default;call model%fit(x)
      end select
    end if
    if(global>=0)then
      model%n_clusters=global;call model%partial_fit()
    end if
    call matrix('centers',model%subcluster_centers_)
    call vector('sub_labels',real(model%subcluster_labels_,dp))
    if(allocated(model%labels_))call vector('labels',real(model%labels_,dp))
    if(query==0)then
      call vector('predict',real(model%predict(qd),dp));call matrix('transform',model%transform(qd))
    else
      call vector('predict',real(model%predict(q),dp));call matrix('transform',model%transform(q))
    end if
    call vector('train_predict',real(model%predict(x),dp))
    call vector('meta',real([model%n_samples_seen_,model%n_features_in_, &
      merge(1,0,model%insufficient_subclusters_)],dp))
    if(allocated(fitted_labels))call vector('fit_predict',real(fitted_labels,dp))
    if(allocated(transformed))call matrix('fit_transform',transformed)
    print '(a)','END'
  end subroutine
  function rows(x,first,last)result(y)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::first,last
    type(csr_matrix)::y
    integer::lo,hi
    lo=x%indptr(first);hi=x%indptr(last+1)-1
    y%n_rows=last-first+1;y%n_cols=x%n_cols
    y%indptr=x%indptr(first:last+1)-lo+1;y%indices=x%indices(lo:hi);y%data=x%data(lo:hi)
  end function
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
