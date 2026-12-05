program reference_logistic_sag_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_logistic_sag,only:logistic_sag_state,logistic_sag_solve
  implicit none
  type(csr_matrix)::x
  type(legacy_random_state)::rng
  type(logistic_sag_state)::state
  real(dp),allocatable::dense(:,:),weight(:),point(:,:),values(:)
  integer,allocatable::target(:),indices(:)
  real(dp)::alpha,beta,tol
  integer::n,p,c,bias,storage,saga,seed,calls,limit,u,i,j,k,nnz,stage,retain,iterations
  logical::converged
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  read(u,*)n,p,c,bias,storage,saga,seed,calls,limit,tol
  allocate(dense(n,p),weight(n),target(n),point(c,p+bias))
  do i=1,n
    read(u,*)dense(i,:)
  end do
  read(u,*)target;read(u,*)weight
  do i=1,c
    read(u,*)point(i,:)
  end do
  x%n_rows=n;x%n_cols=p;allocate(x%indptr(n+1),indices(2*n*p),values(2*n*p));nnz=0
  do i=1,n
    x%indptr(i)=nnz+1
    do k=1,p
      j=k;if(storage==2)j=p-k+1
      if(dense(i,j)/=0)then
        nnz=nnz+1;indices(nnz)=j;values(nnz)=dense(i,j)
        if(storage==2)then
          values(nnz)=1.25_dp*dense(i,j);nnz=nnz+1;indices(nnz)=j;values(nnz)=-.25_dp*dense(i,j)
        end if
      else if(storage==2.and.mod(i-1+j-1+2,3)==0)then
        nnz=nnz+1;indices(nnz)=j;values(nnz)=0
      end if
    end do
  end do
  x%indptr(n+1)=nnz+1;x%indices=indices(:nnz);x%data=values(:nnz)
  call rng%seed(seed)
  do stage=1,calls
    read(u,*)alpha,beta,retain
    if(retain==0)state=logistic_sag_state()
    if(storage==0)then
      call logistic_sag_solve(point,target,weight,alpha,beta,tol,limit,saga==1,rng,state,iterations,converged,dense=dense)
    else
      call logistic_sag_solve(point,target,weight,alpha,beta,tol,limit,saga==1,rng,state,iterations,converged,sparse=x)
    end if
    write(*,*)stage,iterations,merge(1,0,converged),state%num_seen
    write(*,'(*(es25.17e3,1x))')point
    write(*,'(*(es25.17e3,1x))')state%sum_gradient
    write(*,'(*(es25.17e3,1x))')state%gradient_memory
    write(*,'(*(es25.17e3,1x))')state%intercept_sum_gradient
    write(*,*)state%seen
  end do
  close(u)
end program
