program test_logistic_control_search
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:logistic_regression
  use sklearn_parameter_space,only:parameter_set,parameter_item,param
  use sklearn_search_adapters,only:set_search_params
  implicit none
  type(logistic_regression)::model
  type(parameter_set)::parameters
  real(dp)::x(45,2)
  integer::y(45),i
  do i=1,45
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i)];y(i)=mod(i,3)
  end do
  parameters%items=[parameter_item('solver',param('lbfgs')),parameter_item('multi_class',param('ovr')), &
    parameter_item('class_weight',param('balanced'))]
  call set_search_params(model,parameters);call model%fit(x,y)
  call require(model%solver_used_=='lbfgs'.and.model%multi_class_used_=='ovr','search routes actual independent logistic solvers')
  call require(size(model%n_iter_per_class_)==3.and.model%class_weight_mode=='balanced','search preserves per-class controls')
  parameters%items=[parameter_item('class_weight',param()),parameter_item('penalty',param())]
  call set_search_params(model,parameters)
  call require(model%class_weight_mode=='none'.and.model%penalty=='none','typed None resets class weights and penalty')
  call model%fit(x,y)
  call require(model%converged_,'unpenalized OvR refit after parameter replacement')
  print *,'Logistic multiclass/class-weight typed search controls: PASS'
end program
