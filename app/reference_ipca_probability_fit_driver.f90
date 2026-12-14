program reference_ipca_probability_fit_driver
 use sklearn_common,only:dp
 use sklearn_incremental_pca,only:incremental_pca
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(incremental_pca)::model
 real(dp),allocatable::x(:,:),value(:,:)
 integer::n,p,k,b,w,mode,method,u,first,last
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)n,p,k,b,w,mode,method;allocate(x(n,p));read(u,*)x;close(u)
 model%n_components=k;model%batch_size=b;model%whiten=w/=0
 select case(mode)
 case(0);call model%fit(x)
 case(1);call model%fit(csr_from_dense(x))
 case(2)
  do first=1,n,b
   last=min(n,first+b-1);call model%partial_fit(x(first:last,:))
  end do
 end select
 if(method==0)then
  value=model%get_covariance()
 else
  value=model%get_precision()
 end if
 call get_command_argument(2,path);open(newunit=u,file=trim(path),status='replace')
 write(u,'(*(es25.16e3,1x))')value;close(u)
end program
