program reference_gp_compound_driver
  use sklearn_common,only:dp,require
  use sklearn_gp_kernels
  use sklearn_gp_compound
  implicit none
  type(gp_kernel),allocatable::children(:)
  type(compound_kernel)::kernel
  real(dp),allocatable::x(:,:),y(:,:),k(:,:,:),cross(:,:,:),diag(:,:),theta(:),bounds(:,:),g(:,:,:,:)
  integer::input,output,n,m,p,code,mode,operation,i,nk,d,gd
  logical::fixed
  character(1024)::path
  call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
  read(input,*)n,m,p,code,mode,operation;allocate(x(n,p),y(m,p));read(input,*)x;read(input,*)y
  fixed=mode==1;allocate(children(2))
  select case(code)
  case(0);children=[white_covariance(.2_dp,fixed),rbf_covariance(.8_dp,fixed)]
  case(1);children=[rbf_covariance(spread(.8_dp,1,p),fixed),matern_covariance(spread(1.1_dp,1,p),1.5_dp,fixed)]
  case(2);children=[constant_covariance(1.3_dp,fixed)*rbf_covariance(.8_dp,fixed),rational_quadratic_covariance(.7_dp,.9_dp,fixed,fixed)]
  case(3);children=[rbf_covariance(spread(.8_dp,1,p),fixed),constant_covariance(1.3_dp,fixed)]
  case(4);children=[dot_product_covariance(.2_dp,fixed),white_covariance(.1_dp,fixed)+rbf_covariance(.8_dp,fixed)]
  case(5);children=[rbf_covariance(.8_dp,.true.),white_covariance(.2_dp,.true.)]
  case(6);deallocate(children);allocate(children(1));children(1)=matern_covariance(.8_dp,2.5_dp,fixed)
  case(7);deallocate(children);allocate(children(0))
  case(8);children=[rbf_covariance(.8_dp,fixed)**2,white_covariance(.2_dp,fixed)]
  case(9);children=[periodic_covariance(.8_dp,1.2_dp,fixed,fixed),matern_covariance(spread(.8_dp,1,p),.5_dp,fixed)]
  end select
  if(mode==2.and.size(children)>0)children(size(children))=white_covariance(.2_dp,.true.)
  do i=1,size(children)
    d=children(i)%n_dims();allocate(bounds(d,2));bounds(:,1)=log(.02_dp*i);bounds(:,2)=log(2._dp*i)
    children(i)=children(i)%with_bounds(bounds);deallocate(bounds)
  enddo
  kernel=compound_covariance(children)
  if(operation==2)then
    write(output,*)merge(1,0,kernel%is_stationary()),merge(1,0,kernel%requires_vector_input());close(output);stop
  endif
  k=kernel%matrix(x);cross=kernel%matrix(x,y);diag=kernel%diag(x)
  if(operation==3)then
    allocate(theta(0),bounds(0,2))
  else
    theta=kernel%theta();bounds=kernel%bounds()
  endif
  if(operation==1)then
    g=kernel%gradient(x)
  else
    allocate(g(n,n,0,size(children)))
  endif
  nk=size(children);d=size(theta);gd=size(g,3)
  write(output,*)n,m,nk,d,gd,size(bounds,1),size(bounds,2),merge(1,0,kernel%is_stationary()),merge(1,0,kernel%requires_vector_input())
  write(output,'(*(es25.16e3,1x))')k
  write(output,'(*(es25.16e3,1x))')cross
  write(output,'(*(es25.16e3,1x))')diag
  write(output,'(*(es25.16e3,1x))')theta
  write(output,'(*(es25.16e3,1x))')bounds
  write(output,'(*(es25.16e3,1x))')g
  close(input);close(output)
end program
