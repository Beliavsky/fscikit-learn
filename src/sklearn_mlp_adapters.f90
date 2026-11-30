! Native MLP constructor-copy and parameter adapters (MIT).
! Constructor fields follow sklearn 1.6.1 neural_network/_multilayer_perceptron.py.
module sklearn_mlp_adapters
 use sklearn_common,only:require
 use sklearn_parameter_space,only:parameter_set
 use sklearn_neural_network,only:mlp_classifier,mlp_regressor
 implicit none
 private
 public::reset_mlp_fit,set_mlp_params
contains
 subroutine reset_mlp_fit(model)
  class(*),intent(inout)::model
  type(mlp_classifier)::classifier
  type(mlp_regressor)::regressor
  select type(model)
  type is(mlp_classifier)
   if(allocated(model%hidden_layer_sizes)) classifier%hidden_layer_sizes=model%hidden_layer_sizes
   classifier%activation=model%activation
   classifier%solver=model%solver
   classifier%alpha=model%alpha
   classifier%batch_size=model%batch_size
   classifier%learning_rate=model%learning_rate
   classifier%learning_rate_init=model%learning_rate_init
   classifier%power_t=model%power_t
   classifier%max_iter=model%max_iter
   classifier%shuffle=model%shuffle
   classifier%random_state=model%random_state
   classifier%tol=model%tol
   classifier%warm_start=model%warm_start
   classifier%momentum=model%momentum
   classifier%nesterovs_momentum=model%nesterovs_momentum
   classifier%early_stopping=model%early_stopping
   classifier%validation_fraction=model%validation_fraction
   classifier%beta_1=model%beta_1
   classifier%beta_2=model%beta_2
   classifier%epsilon=model%epsilon
   classifier%n_iter_no_change=model%n_iter_no_change
   classifier%max_fun=model%max_fun
   model=classifier
  type is(mlp_regressor)
   if(allocated(model%hidden_layer_sizes)) regressor%hidden_layer_sizes=model%hidden_layer_sizes
   regressor%activation=model%activation
   regressor%solver=model%solver
   regressor%alpha=model%alpha
   regressor%batch_size=model%batch_size
   regressor%learning_rate=model%learning_rate
   regressor%learning_rate_init=model%learning_rate_init
   regressor%power_t=model%power_t
   regressor%max_iter=model%max_iter
   regressor%shuffle=model%shuffle
   regressor%random_state=model%random_state
   regressor%tol=model%tol
   regressor%warm_start=model%warm_start
   regressor%momentum=model%momentum
   regressor%nesterovs_momentum=model%nesterovs_momentum
   regressor%early_stopping=model%early_stopping
   regressor%validation_fraction=model%validation_fraction
   regressor%beta_1=model%beta_1
   regressor%beta_2=model%beta_2
   regressor%epsilon=model%epsilon
   regressor%n_iter_no_change=model%n_iter_no_change
   regressor%max_fun=model%max_fun
   model=regressor
  end select
 end subroutine
 subroutine set_mlp_params(model,parameters)
  class(*),intent(inout)::model
  type(parameter_set),intent(in)::parameters
  integer::i
  if(.not.allocated(parameters%items)) return
  select type(model)
  type is(mlp_classifier)
   do i=1,size(parameters%items)
    associate(item=>parameters%items(i))
     select case(item%name)
     case('hidden_layer_sizes');model%hidden_layer_sizes=[item%value%as_integer()]
     case('activation');model%activation=item%value%as_text()
     case('solver');model%solver=item%value%as_text()
     case('alpha');model%alpha=item%value%as_real()
     case('batch_size')
      if(item%value%kind==4) then
       call require(item%value%as_text()=='auto','MLP batch size text must be auto');model%batch_size=0
      else
       model%batch_size=item%value%as_integer()
       call require(model%batch_size>0,'MLP batch size must be positive')
      end if
     case('learning_rate');model%learning_rate=item%value%as_text()
     case('learning_rate_init');model%learning_rate_init=item%value%as_real()
     case('power_t');model%power_t=item%value%as_real()
     case('max_iter');model%max_iter=item%value%as_integer()
     case('shuffle');model%shuffle=item%value%as_logical()
     case('random_state');model%random_state=item%value%as_integer()
     case('tol');model%tol=item%value%as_real()
     case('warm_start');model%warm_start=item%value%as_logical()
     case('momentum');model%momentum=item%value%as_real()
     case('nesterovs_momentum');model%nesterovs_momentum=item%value%as_logical()
     case('early_stopping');model%early_stopping=item%value%as_logical()
     case('validation_fraction');model%validation_fraction=item%value%as_real()
     case('beta_1');model%beta_1=item%value%as_real()
     case('beta_2');model%beta_2=item%value%as_real()
     case('epsilon');model%epsilon=item%value%as_real()
     case('n_iter_no_change');model%n_iter_no_change=item%value%as_integer()
     case('max_fun');model%max_fun=item%value%as_integer()
     case default;call require(.false.,'unsupported MLP scalar constructor parameter')
     end select
    end associate
   end do
  type is(mlp_regressor)
   do i=1,size(parameters%items)
    associate(item=>parameters%items(i))
     select case(item%name)
     case('hidden_layer_sizes');model%hidden_layer_sizes=[item%value%as_integer()]
     case('activation');model%activation=item%value%as_text()
     case('solver');model%solver=item%value%as_text()
     case('alpha');model%alpha=item%value%as_real()
     case('batch_size')
      if(item%value%kind==4) then
       call require(item%value%as_text()=='auto','MLP batch size text must be auto');model%batch_size=0
      else
       model%batch_size=item%value%as_integer()
       call require(model%batch_size>0,'MLP batch size must be positive')
      end if
     case('learning_rate');model%learning_rate=item%value%as_text()
     case('learning_rate_init');model%learning_rate_init=item%value%as_real()
     case('power_t');model%power_t=item%value%as_real()
     case('max_iter');model%max_iter=item%value%as_integer()
     case('shuffle');model%shuffle=item%value%as_logical()
     case('random_state');model%random_state=item%value%as_integer()
     case('tol');model%tol=item%value%as_real()
     case('warm_start');model%warm_start=item%value%as_logical()
     case('momentum');model%momentum=item%value%as_real()
     case('nesterovs_momentum');model%nesterovs_momentum=item%value%as_logical()
     case('early_stopping');model%early_stopping=item%value%as_logical()
     case('validation_fraction');model%validation_fraction=item%value%as_real()
     case('beta_1');model%beta_1=item%value%as_real()
     case('beta_2');model%beta_2=item%value%as_real()
     case('epsilon');model%epsilon=item%value%as_real()
     case('n_iter_no_change');model%n_iter_no_change=item%value%as_integer()
     case('max_fun');model%max_fun=item%value%as_integer()
     case default;call require(.false.,'unsupported MLP scalar constructor parameter')
     end select
    end associate
   end do
  class default;call require(.false.,'MLP parameter adapter requires an MLP')
  end select
 end subroutine
end module
