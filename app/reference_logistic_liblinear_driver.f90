program reference_logistic_liblinear_driver
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_logistic_liblinear,only:logistic_liblinear_solve
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(csr_matrix)::x,grouped
  type(legacy_random_state)::rng
  real(dp),allocatable::dense(:,:),target(:),cost(:),values(:),w(:)
  integer,allocatable::rows(:),indices(:)
  integer::n,p,solver,seed,max_iter,storage,i,j,k,count_values,unit,iterations,offset,a,b
  real(dp)::tol,bias
  logical::converged
  character(1024)::path
  call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
  read(unit,*)n,p,solver,seed,max_iter,storage,tol,bias
  allocate(dense(n,p),target(n),cost(n))
  do i=1,n
    read(unit,*)dense(i,:)
  end do
  read(unit,*)target;read(unit,*)cost;close(unit)
  x%n_rows=n;x%n_cols=p+merge(1,0,bias>0)
  allocate(x%indptr(n+1),values(2*n*p+n),indices(2*n*p+n));count_values=0
  do i=1,n
    x%indptr(i)=count_values+1
    do k=1,p
      j=k;if(storage==2)j=p-k+1
      if(dense(i,j)/=0)then
        count_values=count_values+1;indices(count_values)=j;values(count_values)=dense(i,j)
        if(storage==2)then
          values(count_values)=1.25_dp*dense(i,j);count_values=count_values+1
          indices(count_values)=j;values(count_values)=-.25_dp*dense(i,j)
        end if
      else if(storage==2.and.mod(i-1+j-1+2,3)==0)then
        count_values=count_values+1;indices(count_values)=j;values(count_values)=0
      end if
    end do
    if(bias>0)then
      count_values=count_values+1;indices(count_values)=p+1;values(count_values)=bias
    end if
  end do
  x%indptr(n+1)=count_values+1;x%data=values(:count_values);x%indices=indices(:count_values)
  rows=[pack([(i,i=1,n)],target<0),pack([(i,i=1,n)],target>0)]
  call require(size(rows)==n,'driver requires binary nonzero target values')
  grouped%n_rows=n;grouped%n_cols=x%n_cols;allocate(grouped%indptr(n+1),grouped%indices(count_values),grouped%data(count_values))
  offset=0;grouped%indptr(1)=1
  do i=1,n
    a=x%indptr(rows(i));b=x%indptr(rows(i)+1)-1
    grouped%indices(offset+1:offset+b-a+1)=x%indices(a:b);grouped%data(offset+1:offset+b-a+1)=x%data(a:b)
    offset=offset+b-a+1;grouped%indptr(i+1)=offset+1
  end do
  call rng%seed(seed)
  call logistic_liblinear_solve(grouped,target(rows),cost(rows),solver,tol,max_iter,rng,w,iterations,converged)
  write(*,*)iterations,merge(1,0,converged)
  write(*,'(*(es25.17e3,1x))')w
end program
