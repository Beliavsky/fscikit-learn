program reference_incremental_probability_driver
 use sklearn_common,only:dp
 use sklearn_incremental_pca,only:incremental_pca
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(incremental_pca)::model
 real(dp),allocatable::x(:,:),value(:,:)
 integer::n,p,k,b,w,mode,method,u,v,i
 character(1024)::arg
 call get_command_argument(1,arg);open(newunit=u,file=trim(arg),status='old')
 call get_command_argument(2,arg);open(newunit=v,file=trim(arg),status='replace')
 read(u,*)n,p,k,b,w,mode,method;allocate(x(n,p));read(u,*)x;close(u)
 model%n_components=k;model%batch_size=b;model%whiten=w==1
 select case(mode)
 case(0);call model%fit(x)
 case(1);call model%fit(csr_from_dense(x))
 case(2)
  do i=1,n,b
   call model%partial_fit(x(i:min(n,i+b-1),:))
  end do
 end select
 if(method==0)then
  value=model%get_covariance()
 else
  value=model%get_precision()
 end if
 write(v,*)value;close(v)
end program
