! GP parameter contracts follow sklearn 1.6.1 base.py, _gpc.py and _gpr.py.
! Typed parameter-grid integration is original MIT code; BSD notices retained.
module sklearn_gp_search
 use sklearn_common,only:dp,require
 use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
 use sklearn_gp_kernels,only:gp_kernel,gp_kernel_parameter
 use sklearn_parameter_space,only:parameter_value,parameter_set
 implicit none
 private
 public::set_gp_parameter,set_gp_kernel_batch
contains
 subroutine set_gp_kernel_batch(model,name,batch,origin,consumed,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name,origin
  type(parameter_set),intent(in)::batch
  logical,intent(inout)::consumed(:)
  logical,intent(out)::done
  type(gp_kernel)::kernel
  type(gp_kernel_parameter),allocatable::updates(:)
  character(:),allocatable::prefix,full,stem
  logical::reset_default
  integer::i,n,j
  done=.false.
  if(name/='kernel'.and.index(name,'kernel__')/=1)return
  select type(model)
  type is(gaussian_process_regressor);kernel=model%kernel
  type is(gaussian_process_classifier);kernel=model%kernel
  class default;return
  end select
  done=.true.;prefix=origin(:len(origin)-len(name));stem=prefix//'kernel__';n=0;reset_default=.false.
  do i=1,size(batch%items)
   full=batch%items(i)%name
   if(full==prefix//'kernel')then
    if(batch%items(i)%value%kind==5)then
     kernel=gp_kernel();reset_default=.true.
    else
     kernel=batch%items(i)%value%as_gp_kernel();reset_default=.false.
    endif
    consumed(i)=.true.
   else if(index(full,stem)==1)then
    n=n+1
   endif
  enddo
  allocate(updates(n));j=0
  do i=1,size(batch%items)
   full=batch%items(i)%name;if(index(full,stem)/=1)cycle
   j=j+1;updates(j)%name=full(len(stem)+1:);updates(j)%kind=batch%items(i)%value%kind
   select case(updates(j)%kind)
   case(1,2);updates(j)%scalar=batch%items(i)%value%as_real()
   case(4);updates(j)%text=batch%items(i)%value%as_text()
   case(6);updates(j)%vector=batch%items(i)%value%as_real_vector()
   case(7);updates(j)%child=batch%items(i)%value%as_gp_kernel()
   case(8);updates(j)%matrix=batch%items(i)%value%as_real_matrix()
   end select
   consumed(i)=.true.
  enddo
  if(n>0)then
   call require(kernel%is_set(),'nested GP kernel parameters require a configured kernel')
   kernel=kernel%with_parameters(updates)
  endif
  select type(model)
  type is(gaussian_process_regressor)
   model%kernel=kernel
   if(reset_default)then
    model%amplitude=1;model%length_scale=1;model%noise_level=0
   endif
  type is(gaussian_process_classifier)
   model%kernel=kernel
   if(reset_default)then
    model%amplitude=1;model%length_scale=1
   endif
  end select
 end subroutine
 subroutine set_named_bounds(kernel,leaf,value)
  type(gp_kernel),intent(inout)::kernel
  character(*),intent(in)::leaf
  type(parameter_value),intent(in)::value
  real(dp),allocatable::bounds(:,:),pair(:)
  if(value%kind==4)then
   call require(value%as_text()=='fixed','GP bounds text must be fixed')
   kernel=kernel%with_parameter_bounds(leaf,reshape([real(dp)::],[0,2]),fixed=.true.)
  else
   if(value%kind==8)then
    bounds=value%as_real_matrix()
   else
    call require(value%kind==6,'GP bounds must be a pair, matrix or fixed')
    pair=value%as_real_vector();call require(size(pair)==2,'GP bounds pair must have two entries')
    bounds=reshape(pair,[1,2])
   endif
   kernel=kernel%with_parameter_bounds(leaf,bounds)
  endif
 end subroutine
 subroutine set_kernel(kernel,name,value,paired_bounds)
  type(gp_kernel),intent(inout)::kernel
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  type(parameter_value),optional,intent(in)::paired_bounds
  character(:),allocatable::leaf
  type(gp_kernel_parameter)::text_update(1)
  if(name=='kernel')then
   if(value%kind==5)then
    kernel=gp_kernel()
   else
    kernel=value%as_gp_kernel()
   endif
  else
   call require(kernel%is_set(),'nested GP kernel parameters require a configured kernel')
   leaf=name(9:)
   if(value%kind==4)then
    if(leaf=='metric'.or.index(leaf,'__metric')>0)then
     text_update(1)%name=leaf;text_update(1)%kind=4;text_update(1)%text=value%as_text()
     kernel=kernel%with_parameters(text_update);return
    endif
   endif
   if(present(paired_bounds))then
    ! Apply an ARD value/bounds pair atomically, as grouped sklearn set_params.
    kernel=kernel%with_parameter_bounds(leaf//'_bounds',reshape([1.e-5_dp,1.e5_dp],[1,2]))
   endif
   if(value%kind==7)then
    kernel=kernel%with_child(leaf,value%as_gp_kernel())
   else if(len(leaf)>7)then
    if(leaf(len(leaf)-6:)=='_bounds')then
     call set_named_bounds(kernel,leaf,value);return
    endif
    if(value%kind==6)then
     kernel=kernel%with_parameter(leaf,value%as_real_vector())
    else
     kernel=kernel%with_parameter(leaf,[value%as_real()])
    endif
   else if(value%kind==6)then
    kernel=kernel%with_parameter(leaf,value%as_real_vector())
   else
    kernel=kernel%with_parameter(leaf,[value%as_real()])
   endif
   if(present(paired_bounds))call set_named_bounds(kernel,leaf//'_bounds',paired_bounds)
  endif
 end subroutine
 subroutine set_gp_parameter(model,name,value,done,paired_bounds)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  type(parameter_value),optional,intent(in)::paired_bounds
  logical,intent(out)::done
  logical::kernel_parameter
  done=.true.;kernel_parameter=name=='kernel'.or.index(name,'kernel__')==1
  select type(model)
  type is(gaussian_process_regressor)
   if(kernel_parameter)then
    call set_kernel(model%kernel,name,value,paired_bounds)
    if(name=='kernel'.and.value%kind==5)then
     model%amplitude=1;model%length_scale=1;model%noise_level=0
    endif
    return
   endif
   select case(name)
   case('alpha')
    if(value%kind==6)then
     model%alpha_values=value%as_real_vector()
    else
     model%alpha=value%as_real();if(allocated(model%alpha_values))deallocate(model%alpha_values)
    endif
   case('normalize_y');model%normalize_y=value%as_logical()
   case('n_targets')
    if(value%kind==5)then
     model%n_targets=0
    else
     model%n_targets=value%as_integer()
    endif
   case('optimizer')
    if(value%kind==5)then
     model%optimizer='none'
    else
     model%optimizer=value%as_text()
     call require(model%optimizer=='fmin_l_bfgs_b','GP optimizer grid value must be None or fmin_l_bfgs_b')
    endif
   case('n_restarts_optimizer');model%n_restarts_optimizer=value%as_integer()
   case('random_state')
    if(value%kind==5)then
     model%random_state=0
    else
     model%random_state=value%as_integer()
    endif
   case default;done=.false.
   end select
  type is(gaussian_process_classifier)
   if(kernel_parameter)then
    call set_kernel(model%kernel,name,value,paired_bounds)
    if(name=='kernel'.and.value%kind==5)then
     model%amplitude=1;model%length_scale=1
    endif
    return
   endif
   select case(name)
   case('multi_class');model%multi_class=value%as_text()
   case('warm_start');model%warm_start=value%as_logical()
   case('max_iter_predict');model%max_iter_predict=value%as_integer()
   case('n_restarts_optimizer');model%n_restarts_optimizer=value%as_integer()
   case('optimizer')
    if(value%kind==5)then
     model%optimizer='none'
    else
     model%optimizer=value%as_text()
     call require(model%optimizer=='fmin_l_bfgs_b','GP optimizer grid value must be None or fmin_l_bfgs_b')
    endif
   case('random_state')
    if(value%kind==5)then
     model%random_state=0
    else
     model%random_state=value%as_integer()
    endif
   case default;done=.false.
   end select
  class default;done=.false.
  end select
 end subroutine
end module
