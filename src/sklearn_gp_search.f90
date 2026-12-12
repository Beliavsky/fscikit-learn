! GP parameter contracts follow sklearn 1.6.1 base.py, _gpc.py and _gpr.py.
! Typed parameter-grid integration is original MIT code; BSD notices retained.
module sklearn_gp_search
 use sklearn_common,only:dp,require
 use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
 use sklearn_gp_kernels,only:gp_kernel
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::set_gp_parameter
contains
 subroutine set_kernel(kernel,name,value)
  type(gp_kernel),intent(inout)::kernel
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  if(name=='kernel')then
   if(value%kind==5)then
    kernel=gp_kernel()
   else
    kernel=value%as_gp_kernel()
   endif
  else
   call require(kernel%is_set(),'nested GP kernel parameters require a configured kernel')
   if(value%kind==6)then
    kernel=kernel%with_parameter(name(9:),value%as_real_vector())
   else
    kernel=kernel%with_parameter(name(9:),[value%as_real()])
   endif
  endif
 end subroutine
 subroutine set_gp_parameter(model,name,value,done)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::done
  logical::kernel_parameter
  done=.true.;kernel_parameter=name=='kernel'.or.index(name,'kernel__')==1
  select type(model)
  type is(gaussian_process_regressor)
   if(kernel_parameter)then
    call set_kernel(model%kernel,name,value)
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
    call set_kernel(model%kernel,name,value)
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
