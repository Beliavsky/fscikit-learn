! sklearn 1.6.1 named scorer factories (BSD-3-Clause reference).
! Owned configuration and explicit typed target bindings are MIT integration.
module sklearn_scorers
 use sklearn_common,only:dp,require
 use sklearn_named_metrics,only:known_scorer,get_scorer_names
 use sklearn_search_adapters,only:native_scorer_score
 use sklearn_matrix_scorers,only:native_matrix_score
 use sklearn_metric_scorers,only:make_scorer,metric_scorer,metric_response
 implicit none
 private
 public::named_scorer,get_scorer,get_scorer_names
 public::make_scorer,metric_scorer,metric_response
 type::named_scorer
  private
  character(64)::scoring=''
 contains
  procedure::name=>scorer_name
  procedure,private::score_real,score_integer,score_real_matrix,score_integer_matrix,score_logical_matrix
  generic::score=>score_real,score_integer,score_real_matrix,score_integer_matrix,score_logical_matrix
 end type
contains
 function get_scorer(name) result(scorer)
  character(*),intent(in)::name
  type(named_scorer)::scorer
  call require(known_scorer(name),'unknown or unbound scorer name')
  scorer%scoring=name
 end function
 function scorer_name(self) result(name)
  class(named_scorer),intent(in)::self
  character(:),allocatable::name
  name=trim(self%scoring)
 end function
 real(dp) function score_real(self,model,x,y,sample_weight) result(value)
  class(named_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:),y(:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=native_scorer_score(model,x,self%scoring,yr=y,sample_weight=sample_weight)
 end function
 real(dp) function score_integer(self,model,x,y,sample_weight) result(value)
  class(named_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  integer,intent(in)::y(:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=native_scorer_score(model,x,self%scoring,yi=y,sample_weight=sample_weight)
 end function
 real(dp) function score_real_matrix(self,model,x,y,sample_weight) result(value)
  class(named_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),intent(in)::y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=native_matrix_score(model,x,self%scoring,y,sample_weight)
 end function
 real(dp) function score_integer_matrix(self,model,x,y,sample_weight) result(value)
  class(named_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  integer,intent(in)::y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=native_matrix_score(model,x,self%scoring,real(y,dp),sample_weight)
 end function
 real(dp) function score_logical_matrix(self,model,x,y,sample_weight) result(value)
  class(named_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  logical,intent(in)::y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=native_matrix_score(model,x,self%scoring,merge(1._dp,0._dp,y),sample_weight)
 end function
end module
