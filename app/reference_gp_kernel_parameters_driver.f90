program reference_gp_kernel_parameters_driver
 use sklearn_common,only:dp
 use sklearn_gp_kernels
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 implicit none
 type(gaussian_process_regressor)::reg
 type(pipeline)::pipe
 type(standard_scaler)::scale
 type(parameter_set)::settings
 type(gp_kernel)::kernel
 real(dp),allocatable::x(:,:),q(:,:),y(:),numbers(:,:),theta(:),gradient(:),prediction(:),sd(:)
 real(dp)::value,likelihood
 integer::u,v,total,id,n,f,m,base,updates,prefix,i,kind,rows,cols,code,phases,phase
 character(512)::input,output,name,word
 ! Preserve this fixture's optimizer configuration.
 reg%optimizer='none'
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');open(newunit=v,file=trim(output),status='replace');read(u,*)total
 do id=1,total
  read(u,*)n,f,m,base,prefix,phases;allocate(x(n,f),q(m,f),y(n));read(u,*)x;read(u,*)q;read(u,*)y
  reg=gaussian_process_regressor(optimizer='none');reg%alpha=.1_dp;reg%kernel=make_kernel(base)
  if(prefix==1)then
   pipe=pipeline();allocate(pipe%steps(2));pipe%steps(1)%name='scale';allocate(pipe%steps(1)%model,source=scale)
   pipe%steps(2)%name='gp';allocate(pipe%steps(2)%model,source=reg)
  endif
  do phase=1,phases
   read(u,*)updates
  allocate(settings%items(updates))
  do i=1,updates
   read(u,*)name,kind,rows,cols;settings%items(i)%name=trim(name)
   select case(kind)
   case(1);read(u,*)value;settings%items(i)%value=param(value)
   case(4);read(u,*)word;settings%items(i)%value=param(trim(word))
   case(5);read(u,*)word;settings%items(i)%value=param()
   case(6,8)
    allocate(numbers(rows,cols));read(u,*)numbers
    if(kind==6)then
     settings%items(i)%value=param(numbers(:,1))
    else
     settings%items(i)%value=param(numbers)
    endif
    deallocate(numbers)
   case(7);read(u,*)code;settings%items(i)%value=param(make_kernel(code))
   end select
  enddo
   if(prefix==1)then
    call set_search_params(pipe,settings)
   else
    call set_search_params(reg,settings)
   endif
   deallocate(settings%items)
  enddo
  if(prefix==1)then
   select type(child=>pipe%steps(2)%model)
   type is(gaussian_process_regressor);reg=child
   end select
  endif
  kernel=reg%kernel;theta=kernel%theta();call reg%fit(x,y);prediction=reg%predict(q);sd=reg%predict_std(q)
  likelihood=reg%log_marginal_likelihood(theta,gradient)
  write(v,*)id,n,m,kernel%n_dims();write(v,*)kernel%matrix(x);write(v,*)kernel%matrix(x,q);write(v,*)kernel%diag(q)
  write(v,*)theta;write(v,*)kernel%bounds();write(v,*)kernel%gradient(x);write(v,*)prediction;write(v,*)sd
  write(v,*)likelihood;write(v,*)gradient
  deallocate(x,q,y,theta,gradient,prediction,sd)
 enddo
 close(u);close(v)
contains
 recursive function make_kernel(code)result(k)
  integer,intent(in)::code
  type(gp_kernel)::k
  real(dp)::bounds(3,2)
  bounds(:,1)=[.1_dp,.2_dp,.3_dp];bounds(:,2)=[1._dp,2._dp,3._dp]
  select case(code)
  case(0);k=rbf_covariance(1.2_dp)
  case(1);k=matern_covariance([.5_dp,.8_dp,1.1_dp],1.5_dp)
  case(2);k=constant_covariance(1.3_dp)*rbf_covariance([.5_dp,.8_dp,1.1_dp])+white_covariance(.03_dp)
  case(3);k=(rational_quadratic_covariance(.7_dp,.8_dp)*periodic_covariance(.9_dp,1.2_dp)+dot_product_covariance(.5_dp))+white_covariance(.03_dp)
  case(4);k=make_kernel(2)**2
  case(5);k=constant_covariance(1.3_dp)*matern_covariance([.5_dp,.8_dp,1.1_dp],1.5_dp,.true.)+white_covariance(.03_dp,.true.)
  case(6);k=dot_product_covariance(.5_dp)
  case(7);k=white_covariance(.03_dp)
  case(8);k=constant_covariance(1.3_dp)
  case(9);k=rational_quadratic_covariance(.7_dp,.8_dp)
  case(10);k=periodic_covariance(.9_dp,1.2_dp)
  case(11);k=rbf_covariance([.5_dp,.8_dp,1.1_dp],.true.)
  case(12);k=matern_covariance(1.2_dp,2.5_dp)
  case(13);k=dot_product_covariance(.4_dp)+white_covariance(.01_dp)
  case(14);k=rbf_covariance([.4_dp,.7_dp,.9_dp]);k=k%with_bounds(log(bounds))
  case(15);k=rbf_covariance(.8_dp);k=k%with_bounds(reshape(log([.2_dp,2._dp]),[1,2]))
  case(16);k=white_covariance(.05_dp,.true.)
  end select
 end function
end program
