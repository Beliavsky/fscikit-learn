! Internal typed bridge for recursive dense compositions; original MIT code.
module sklearn_transformer_protocol
  use sklearn_common, only: dp,require
  use sklearn_feature_extraction, only: feature_string
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_response_storage,only:matrix_prediction
  implicit none
  private
  public :: dense_transformer
  type, abstract :: dense_transformer
  contains
    procedure(fit_interface), deferred :: fit_data
    procedure(map_interface), deferred :: map_data
    procedure(names_interface), deferred :: feature_names
    procedure :: fit_map_data=>protocol_fit_map
    procedure::fit_storage=>protocol_fit_storage
    procedure::fit_map_storage=>protocol_fit_map_storage
    procedure::map_storage=>protocol_map_storage
    procedure::map_storage_mutable=>protocol_map_storage_mutable
    procedure::bridge_predict_distribution=>protocol_predict_distribution
    procedure::bridge_response_readonly=>protocol_response_readonly
    procedure::bridge_score_readonly=>protocol_score_readonly
    procedure::bridge_response_mutable=>protocol_response_mutable
    procedure::bridge_score_mutable=>protocol_score_mutable
    procedure::bridge_samples_mutable=>protocol_samples_mutable
    procedure::bridge_metadata=>protocol_metadata
    procedure::bridge_prediction_rank=>protocol_prediction_rank
    procedure::bridge_target_rank=>protocol_target_rank
    procedure::inverse_storage=>protocol_inverse_storage
    procedure :: inverse_data=>protocol_inverse
    procedure :: can_inverse=>protocol_no_inverse
    procedure :: can_transform=>protocol_true
    procedure :: is_fitted=>protocol_false
    procedure :: bridge_reset=>protocol_reset
    procedure :: bridge_fit_unsupervised=>protocol_fit_unsupervised
    procedure :: bridge_fit_regression=>protocol_fit_regression
    procedure :: bridge_fit_classification_matrix=>protocol_fit_classification_matrix
    procedure :: bridge_fit_classification=>protocol_fit_classification
    procedure :: bridge_allows_nan=>protocol_false
    procedure :: bridge_pairwise=>protocol_false
    procedure :: bridge_regression=>protocol_regression
    procedure :: bridge_kind=>protocol_zero
    procedure :: bridge_importances=>protocol_importances
    procedure :: bridge_features=>protocol_zero
    procedure :: bridge_supports=>protocol_supports
    procedure :: bridge_classes=>protocol_classes
    procedure :: bridge_predict=>protocol_predict
    procedure :: bridge_component_labels=>protocol_component_labels
    procedure :: bridge_component_proba=>protocol_component_proba
    procedure :: bridge_component_decision=>protocol_component_decision
    procedure :: bridge_labels=>protocol_labels
    procedure :: bridge_matrix=>protocol_matrix
    procedure :: bridge_proba=>protocol_proba
    procedure :: bridge_log_proba=>protocol_proba
    procedure :: bridge_score_samples=>protocol_predict
    procedure :: bridge_weighted_score_storage=>protocol_weighted_score_storage
    procedure :: bridge_score_storage=>protocol_score_storage
    procedure :: bridge_samples_storage=>protocol_samples_storage
    procedure :: bridge_score_unsupervised=>protocol_score_unsupervised
    procedure :: bridge_decision=>protocol_decision
    procedure :: bridge_score_real=>protocol_score_real
    procedure :: bridge_score_integer=>protocol_score_integer
    procedure :: bridge_score_matrix=>protocol_score_matrix
  end type
  abstract interface
    subroutine fit_interface(self,x,feature_names)
      import dense_transformer,dp,feature_string
      class(dense_transformer), intent(inout) :: self
      real(dp), intent(in) :: x(:,:)
      type(feature_string), optional, intent(in) :: feature_names(:)
    end subroutine
    function map_interface(self,x) result(z)
      import dense_transformer,dp
      class(dense_transformer), intent(in) :: self
      real(dp), intent(in) :: x(:,:)
      real(dp), allocatable :: z(:,:)
    end function
    function names_interface(self,input_features) result(names)
      import dense_transformer,feature_string
      class(dense_transformer), intent(in) :: self
      type(feature_string), optional, intent(in) :: input_features(:)
      type(feature_string), allocatable :: names(:)
    end function
  end interface
contains
  recursive subroutine protocol_predict_distribution(self,x,mean,std)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable,intent(out)::mean(:),std(:)
    call require(.false.,'composed estimator has no predict return_std support')
  end subroutine
  recursive function protocol_importances(self,path,norm_order,square)result(scores)
    class(dense_transformer),intent(in)::self
    character(*),intent(in)::path
    real(dp),intent(in)::norm_order
    logical,optional,intent(in)::square
    real(dp),allocatable::scores(:)
    call require(.false.,'composed estimator has no requested importance attribute')
  end function
  recursive integer function protocol_prediction_rank(self)result(rank)
    class(dense_transformer),intent(in)::self
    rank=self%bridge_target_rank()
  end function
  recursive integer function protocol_target_rank(self)result(rank)
    class(dense_transformer),intent(in)::self
    rank=1
  end function
  recursive function protocol_metadata(self)result(response)
    class(dense_transformer),intent(in)::self
    type(matrix_prediction)::response
    response%vector_response=self%bridge_target_rank()/=2
    if(self%bridge_kind()==1)response%array_classes=self%bridge_classes()
  end function
  recursive function protocol_response_readonly(self,x,method)result(response)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    real(dp),allocatable::vector(:)
    integer,allocatable::labels(:)
    call require(self%bridge_supports(method),'estimator has no requested read-only response')
    response=self%bridge_metadata()
    select case(method)
    case('predict')
      if(self%bridge_kind()==1.or.self%bridge_supports('component_predict'))then
        labels=self%bridge_component_labels(x);response%values=reshape(real(labels,dp),[size(labels),1])
      else
        call require(allocated(x%dense),'default read-only regression bridge requires dense input')
        if(self%bridge_target_rank()==2)then
          response%values=self%bridge_matrix(x%dense)
        else
          vector=self%bridge_predict(x%dense);response%values=reshape(vector,[size(vector),1])
        end if
      end if
    case('predict_proba');response%values=self%bridge_component_proba(x);response%vector_response=.false.
    case('predict_log_proba')
      call require(allocated(x%dense),'default log-probability bridge requires dense input')
      response%values=self%bridge_log_proba(x%dense);response%vector_response=.false.
    case('decision_function');response%values=self%bridge_component_decision(x);response%vector_response=size(response%values,2)==1
    case default;call require(.false.,'unsupported read-only response method')
    end select
  end function
  recursive real(dp)function protocol_score_readonly(self,x,y,sample_weight,vector_target)result(value)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::y(:,:),sample_weight(:)
    logical,optional,intent(in)::vector_target
    logical::vector
    if(.not.present(y))then
      value=self%bridge_weighted_score_storage(x,sample_weight);return
    end if
    call require(allocated(x%dense),'default read-only score bridge requires dense input')
    vector=.false.;if(present(vector_target))vector=vector_target
    if(vector)then
      call require(size(y,2)==1,'vector score bridge requires one target column')
      if(self%bridge_kind()==1)then
        call require(all(y==anint(y)),'classifier score requires integral labels')
        value=self%bridge_score_integer(x%dense,int(y(:,1)),sample_weight)
      else
        value=self%bridge_score_real(x%dense,y(:,1),sample_weight)
      end if
    else
      value=self%bridge_score_matrix(x%dense,y,sample_weight)
    end if
  end function
  recursive function protocol_response_mutable(self,x,method)result(response)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    real(dp),allocatable::vector(:)
    integer,allocatable::labels(:)
    call require(self%bridge_supports(method),'estimator has no requested mutable response')
    response=self%bridge_metadata()
    select case(method)
    case('predict')
      if(self%bridge_kind()==1.or.self%bridge_supports('component_predict'))then
        labels=self%bridge_component_labels(x);response%values=reshape(real(labels,dp),[size(labels),1])
      else
        call require(allocated(x%dense),'default mutable regression bridge requires dense input')
        if(self%bridge_target_rank()==2)then
          response%values=self%bridge_matrix(x%dense)
        else
          vector=self%bridge_predict(x%dense);response%values=reshape(vector,[size(vector),1])
        end if
      end if
    case('predict_proba');response%values=self%bridge_component_proba(x);response%vector_response=.false.
    case('predict_log_proba')
      call require(allocated(x%dense),'default log-probability bridge requires dense input')
      response%values=self%bridge_log_proba(x%dense);response%vector_response=.false.
    case('decision_function');response%values=self%bridge_component_decision(x);response%vector_response=size(response%values,2)==1
    case default;call require(.false.,'unsupported mutable response method')
    end select
  end function
  recursive real(dp)function protocol_score_mutable(self,x,y,sample_weight,vector_target)result(value)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::y(:,:),sample_weight(:)
    logical,optional,intent(in)::vector_target
    logical::vector
    if(.not.present(y))then
      value=self%bridge_weighted_score_storage(x,sample_weight);return
    end if
    call require(allocated(x%dense),'default mutable score bridge requires dense input')
    vector=.false.;if(present(vector_target))vector=vector_target
    if(vector)then
      call require(size(y,2)==1,'vector score bridge requires one target column')
      if(self%bridge_kind()==1)then
        call require(all(y==anint(y)),'classifier score requires integral labels')
        value=self%bridge_score_integer(x%dense,int(y(:,1)),sample_weight)
      else
        value=self%bridge_score_real(x%dense,y(:,1),sample_weight)
      end if
    else
      value=self%bridge_score_matrix(x%dense,y,sample_weight)
    end if
  end function
  recursive function protocol_samples_mutable(self,x)result(values)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    values=self%bridge_samples_storage(x)
  end function
  recursive function protocol_map_storage_mutable(self,x)result(z)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    z=self%map_storage(x)
  end function
  recursive subroutine protocol_fit_classification_matrix(self,x,y,sample_weight)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(.false.,'native transformer has no matrix classification fit bridge')
  end subroutine
  recursive subroutine protocol_fit_classification(self,x,y,sample_weight)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(.false.,'native transformer has no classification fit bridge')
  end subroutine
  recursive function protocol_component_decision(self,x)result(values)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    call require(allocated(x%dense),'component decision bridge requires dense input')
    values=self%bridge_decision(x%dense)
  end function
  recursive function protocol_component_labels(self,x)result(values)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    integer,allocatable::values(:)
    call require(allocated(x%dense),'component prediction bridge requires dense input')
    values=self%bridge_labels(x%dense)
  end function
  recursive function protocol_component_proba(self,x)result(values)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    call require(allocated(x%dense),'component probability bridge requires dense input')
    values=self%bridge_proba(x%dense)
  end function
  recursive real(dp)function protocol_weighted_score_storage(self,x,sample_weight)result(value)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    call require(.not.present(sample_weight),'target-free score does not accept sample_weight')
    value=self%bridge_score_storage(x)
  end function
  recursive real(dp)function protocol_score_storage(self,x)result(value)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    call require(allocated(x%dense),'target-free score bridge requires dense input')
    value=self%bridge_score_unsupervised(x%dense)
  end function
  recursive function protocol_samples_storage(self,x)result(values)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:)
    call require(allocated(x%dense),'score_samples bridge requires dense input')
    values=self%bridge_score_samples(x%dense)
  end function
  subroutine protocol_reset(self)
    class(dense_transformer),intent(inout)::self
  end subroutine
  recursive subroutine protocol_fit_unsupervised(self,x,sample_weight)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    call require(.not.present(sample_weight),'native transformer has no target-free fitting weight route')
    call self%fit_storage(x)
  end subroutine
  subroutine protocol_fit_regression(self,x,y,vector_target,sample_weight)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::vector_target
    real(dp),optional,intent(in)::sample_weight(:)
    call require(.false.,'native transformer has no regression fit bridge')
  end subroutine
  function protocol_regression(self,x)result(values)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    allocate(values(0,0));call require(.false.,'native transformer has no regression prediction bridge')
  end function
  recursive subroutine protocol_fit_storage(self,x,feature_names)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    call require(allocated(x%dense),'transformer has no CSR fit bridge')
    call self%fit_data(x%dense,feature_names)
  end subroutine
  recursive function protocol_fit_map_storage(self,x,feature_names)result(z)
    class(dense_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::z
    call require(allocated(x%dense),'transformer has no CSR fit_transform bridge')
    z%dense=self%fit_map_data(x%dense,feature_names)
  end function
  recursive function protocol_map_storage(self,x)result(z)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    call require(allocated(x%dense),'transformer has no CSR transform bridge')
    z%dense=self%map_data(x%dense)
  end function
  recursive function protocol_inverse_storage(self,x)result(z)
    class(dense_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    call require(allocated(x%dense),'transformer has no CSR inverse bridge')
    z%dense=self%inverse_data(x%dense)
  end function
  recursive function protocol_fit_map(self,x,feature_names) result(z)
    class(dense_transformer), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string), optional, intent(in) :: feature_names(:)
    real(dp), allocatable :: z(:,:)
    call self%fit_data(x,feature_names);z=self%map_data(x)
  end function
  function protocol_inverse(self,x) result(z)
    class(dense_transformer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    allocate(z(0,0));call require(.false.,'dense transformer has no inverse_transform')
  end function
  logical function protocol_no_inverse(self) result(available)
    class(dense_transformer), intent(in) :: self
    available=.false.
  end function
  logical function protocol_true(self) result(ok)
    class(dense_transformer), intent(in) :: self
    ok=.true.
  end function
  logical function protocol_false(self) result(ok)
    class(dense_transformer), intent(in) :: self
    ok=.false.
  end function
  integer function protocol_zero(self) result(value)
    class(dense_transformer), intent(in) :: self
    value=0
  end function
  recursive logical function protocol_supports(self,name) result(ok)
    class(dense_transformer), intent(in) :: self
    character(*), intent(in) :: name
    ok=.false.
    select case(name)
    case('fit');ok=.true.
    case('transform','fit_transform','get_feature_names_out');ok=self%can_transform()
    case('inverse_transform');ok=self%can_inverse()
    end select
  end function
  function protocol_classes(self) result(value)
    class(dense_transformer), intent(in) :: self
    integer, allocatable :: value(:)
    allocate(value(0));call require(.false.,'native transformer has no classes delegation')
  end function
  function protocol_predict(self,x) result(value)
    class(dense_transformer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: value(:)
    allocate(value(0));call require(.false.,'native transformer has no predict delegation')
  end function
  function protocol_labels(self,x) result(value)
    class(dense_transformer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: value(:)
    allocate(value(0));call require(.false.,'native transformer has no labels delegation')
  end function
  function protocol_matrix(self,x) result(value)
    class(dense_transformer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: value(:,:)
    allocate(value(0,0));call require(.false.,'native transformer has no matrix delegation')
  end function
  function protocol_proba(self,x) result(value)
    class(dense_transformer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: value(:,:)
    allocate(value(0,0));call require(.false.,'native transformer has no proba delegation')
  end function
  function protocol_decision(self,x) result(value)
    class(dense_transformer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: value(:,:)
    allocate(value(0,0));call require(.false.,'native transformer has no decision delegation')
  end function
  real(dp) function protocol_score_real(self,x,y,sample_weight) result(value)
    class(dense_transformer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    value=0;call require(.false.,'native transformer has no score delegation')
  end function
  real(dp) function protocol_score_integer(self,x,y,sample_weight) result(value)
    class(dense_transformer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    value=0;call require(.false.,'native transformer has no score delegation')
  end function
  real(dp) function protocol_score_matrix(self,x,y,sample_weight) result(value)
    class(dense_transformer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in) :: y(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    value=0;call require(.false.,'native transformer has no score delegation')
  end function
  real(dp) function protocol_score_unsupervised(self,x) result(value)
    class(dense_transformer), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    value=0;call require(.false.,'native transformer has no unsupervised score delegation')
  end function
end module
