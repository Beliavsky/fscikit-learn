program reference_callable_diffusion_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_semi_supervised,only:label_propagation,label_spreading,diffusion_affinity
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(label_propagation)::lp
  type(label_spreading)::ls
  type(csr_matrix)::x,q
  real(dp),allocatable::xd(:,:),qd(:,:),values(:),prob(:,:),weights(:)
  integer,allocatable::ptr(:),col(:),labels(:),prediction(:),target(:)
  integer::n,p,m,nz,nq,k,max_iter,family,fit_storage,query_storage,ios,i
  real(dp)::gamma,alpha,tol,score
  integer::callback_kind,affinity_storage,calls,trace(4,2)
  character(16)::kernel
  do
    read(*,*,iostat=ios)n,p,m,nz,nq,family,fit_storage,query_storage,k,max_iter,gamma,alpha,tol,kernel,callback_kind,affinity_storage
    if(ios<0)exit
    if(ios/=0)error stop 'invalid diffusion header'
    allocate(ptr(n+1),col(nz),values(nz),labels(n),weights(m),target(m))
    read(*,*)ptr;read(*,*)col;read(*,*)values;read(*,*)labels
    x=csr_from_arrays(n,p,ptr,col,values);deallocate(ptr,col,values)
    allocate(ptr(m+1),col(nq),values(nq))
    read(*,*)ptr;read(*,*)col;read(*,*)values
    q=csr_from_arrays(m,p,ptr,col,values);deallocate(ptr,col,values)
    calls=0;trace=0
    lp%kernel_function=>dd;lp%kernel_dense_sparse=>ds;lp%kernel_sparse_dense=>sd;lp%sparse_kernel_function=>ss
    ls%kernel_function=>dd;ls%kernel_dense_sparse=>ds;ls%kernel_sparse_dense=>sd;ls%sparse_kernel_function=>ss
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
    write(*,'(*(i0,1x))')calls,reshape(transpose(trace),[8])
    deallocate(labels,weights,target)
  end do
contains
  function dd(x,y)result(a)
    real(dp),intent(in)::x(:,:),y(:,:)
    type(diffusion_affinity)::a
    a=matrix(x,y)
  end function
  function ds(x,y)result(a)
    real(dp),intent(in)::x(:,:)
    type(csr_matrix),intent(in)::y
    type(diffusion_affinity)::a
    a=matrix(x,y%to_dense())
  end function
  function sd(x,y)result(a)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    type(diffusion_affinity)::a
    a=matrix(x%to_dense(),y)
  end function
  function ss(x,y)result(a)
    type(csr_matrix),intent(in)::x,y
    type(diffusion_affinity)::a
    a=matrix(x%to_dense(),y%to_dense())
  end function
  function matrix(x,y)result(a)
    real(dp),intent(in)::x(:,:),y(:,:)
    type(diffusion_affinity)::a
    real(dp)::v(size(x,1),size(y,1)),distance
    integer,allocatable::pointer(:),columns(:)
    real(dp),allocatable::data(:)
    integer::i,j,e,n,m,per
    calls=calls+1;n=size(x,1);m=size(y,1)
    if(calls<=4)trace(calls,:)=[n,m]
    do i=1,n
      do j=1,m
        distance=sum((x(i,:)-y(j,:))**2)
        select case(callback_kind)
        case(1);v(i,j)=exp(-.7_dp*distance)
        case(2);v(i,j)=exp(-.7_dp*distance)*(1+.2_dp*tanh(x(i,1))+.1_dp*y(j,1))
        case(3);v(i,j)=0
        case(4);v(i,j)=merge(1._dp,0._dp,x(i,1)==y(j,1))
        case(5);v(i,j)=sin(.7_dp*x(i,1)-1.1_dp*y(j,1))
        case(6);v(i,j)=exp(-.7_dp*distance)
        case(7);v(i,j)=1.e308_dp
        case(8);v(i,j)=merge(1._dp,0._dp,x(i,1)*y(j,1)>0)
        end select
      end do
    end do
    if(callback_kind==6)v(1,m)=ieee_value(0._dp,ieee_quiet_nan)
    if(affinity_storage==0)then
      a%dense=v
    else if(affinity_storage==3)then
      a%sparse=csr_from_dense(v)
    else
      ! Include every explicit zero; duplicate output has reverse column order.
      per=m;if(affinity_storage==2.or.affinity_storage==4)per=2*m
      allocate(pointer(n+1),columns(n*per),data(n*per));e=1;pointer(1)=1
      do i=1,n
        do j=m,1,-1
          columns(e)=j;data(e)=v(i,j);e=e+1
          if(affinity_storage==2.or.affinity_storage==4)then
            data(e-1)=v(i,j)*.5_dp;columns(e)=j;data(e)=v(i,j)*.5_dp
            if(affinity_storage==4.and.i==j)then
              data(e-1)=1.e16_dp;data(e)=1
            end if
            e=e+1
          end if
        end do
        pointer(i+1)=e
      end do
      a%sparse=csr_from_arrays(n,m,pointer,columns,data)
    end if
  end function
end program
