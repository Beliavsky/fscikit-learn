program reference_sparse_label_diffusion_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_semi_supervised,only:label_propagation,label_spreading
  implicit none
  type(label_propagation)::lp
  type(label_spreading)::ls
  type(csr_matrix)::x,q
  real(dp),allocatable::xd(:,:),qd(:,:),values(:),prob(:,:),weights(:)
  integer,allocatable::ptr(:),col(:),labels(:),prediction(:),target(:)
  integer::n,p,m,nz,nq,k,max_iter,family,fit_storage,query_storage,ios,i
  real(dp)::gamma,alpha,tol,score
  character(16)::kernel
  do
    read(*,*,iostat=ios)n,p,m,nz,nq,family,fit_storage,query_storage,k,max_iter,gamma,alpha,tol,kernel
    if(ios<0)exit
    if(ios/=0)error stop 'invalid diffusion header'
    allocate(ptr(n+1),col(nz),values(nz),labels(n),weights(m),target(m))
    read(*,*)ptr;read(*,*)col;read(*,*)values;read(*,*)labels
    x=csr_from_arrays(n,p,ptr,col,values);deallocate(ptr,col,values)
    allocate(ptr(m+1),col(nq),values(nq))
    read(*,*)ptr;read(*,*)col;read(*,*)values
    q=csr_from_arrays(m,p,ptr,col,values);deallocate(ptr,col,values)
    weights=[(real(i,dp),i=1,m)];target=[(merge(-7,11,mod(i,2)==1),i=1,m)]
    if(fit_storage==0)xd=x%to_dense()
    if(query_storage==0)qd=q%to_dense()
    if(family==0)then
      lp%kernel=kernel;lp%gamma=gamma;lp%tol=tol
      lp%n_neighbors=k;lp%max_iter=max_iter
      if(fit_storage==0)then
        call lp%fit(xd,labels)
      else
        call lp%fit(x,labels)
      end if
      if(query_storage==0)then
        prob=lp%predict_proba(qd);prediction=lp%predict(qd)
        score=lp%score(qd,target,weights)
      else
        prob=lp%predict_proba(q);prediction=lp%predict(q)
        score=lp%score(q,target,weights)
      end if
      write(*,'(*(i0,1x))')lp%n_features_in_,size(lp%classes_),lp%n_iter_,merge(1,0,lp%converged_)
      write(*,'(*(i0,1x))')lp%classes_
      write(*,'(*(i0,1x))')lp%transduction_
      write(*,'(*(es25.17e3,1x))')reshape(transpose(lp%label_distributions_),[size(lp%label_distributions_)])
    else
      ls%alpha=alpha
      ls%kernel=kernel;ls%gamma=gamma;ls%tol=tol
      ls%n_neighbors=k;ls%max_iter=max_iter
      if(fit_storage==0)then
        call ls%fit(xd,labels)
      else
        call ls%fit(x,labels)
      end if
      if(query_storage==0)then
        prob=ls%predict_proba(qd);prediction=ls%predict(qd)
        score=ls%score(qd,target,weights)
      else
        prob=ls%predict_proba(q);prediction=ls%predict(q)
        score=ls%score(q,target,weights)
      end if
      write(*,'(*(i0,1x))')ls%n_features_in_,size(ls%classes_),ls%n_iter_,merge(1,0,ls%converged_)
      write(*,'(*(i0,1x))')ls%classes_
      write(*,'(*(i0,1x))')ls%transduction_
      write(*,'(*(es25.17e3,1x))')reshape(transpose(ls%label_distributions_),[size(ls%label_distributions_)])
    end if
    write(*,'(*(es25.17e3,1x))')reshape(transpose(prob),[size(prob)])
    write(*,'(*(i0,1x))')prediction
    write(*,'(es25.17e3)')score
    deallocate(labels,weights,target)
  end do
end program
