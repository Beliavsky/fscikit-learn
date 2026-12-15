module sklearn_neighbors
  use,intrinsic::ieee_exceptions
  use,intrinsic::iso_c_binding,only:c_loc,c_associated
  use,intrinsic::iso_fortran_env,only:int64
  use sklearn_neighbor_query,only:neighbor_query_state,check_neighbor_x
  use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
  use sklearn_neighbor_sparse_query,only:sparse_neighbor_controls,sparse_kneighbors,sparse_radius_graph
  use sklearn_neighbor_sparse_query,only:sparse_training_kneighbors
  use sklearn_pairwise_reductions,only:row_distance
  use sklearn_pairwise_chunks,only:pairwise_distances_chunked,pairwise_distance_iterator,distance_chunk
  use sklearn_neighbor_selection,only:argkmin_order,pairwise_knn_order
  use sklearn_nca, only: neighborhood_components_analysis
  use sklearn_label_binarization,only:label_set
  use sklearn_neighbor_graph, only: kneighbors_transformer,radius_neighbors_transformer
  use sklearn_neighbor_functions,only:kneighbors_graph,radius_neighbors_graph,sort_graph_by_row_values, &
    brute_kneighbors_graph,brute_radius_neighbors_graph
  use sklearn_sparse, only: csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_common
  use sklearn_distance_metrics,only:distance_metric
  use sklearn_outlier, only: local_outlier_factor
  use sklearn_density, only: kernel_density
  use sklearn_model_distances, only: pairwise_distances
  use sklearn_metrics, only: accuracy_score,r2_score
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_negative_inf
  implicit none
  private
  public :: neighborhood_components_analysis
  public :: nearest_neighbors,kneighbors_classifier,kneighbors_regressor,neighbor_metric_parameters
  public :: neighbor_probability,label_set,radius_neighbor_row
  public :: lle_neighbor_input ! Internal functional-LLE bridge; hidden by sklearn facade.
  ! Owned ragged query rows adapt sklearn radius distances/indices arrays.
  type :: radius_neighbor_row
    real(dp),allocatable::distances(:)
    integer,allocatable::indices(:)
  end type
  type :: neighbor_probability
    integer,allocatable::classes(:)
    real(dp),allocatable::values(:,:)
  end type
  public :: radius_neighbors_classifier,radius_neighbors_regressor,nearest_centroid
  public :: local_outlier_factor
  public :: kernel_density
  public :: kneighbors_transformer,radius_neighbors_transformer,csr_matrix,csr_from_dense,csr_from_arrays
  public :: kneighbors_graph,radius_neighbors_graph,sort_graph_by_row_values
  character(16),parameter::extended_supervised_metrics(*)=[character(16)::'haversine','braycurtis','canberra', &
    'hamming','dice','jaccard','rogerstanimoto','russellrao','sokalmichener','sokalsneath', &
    'correlation','yule','nan_euclidean']
  type :: nearest_neighbors
    type(neighbor_metric_parameters)::metric_params
    type(neighbor_metric_parameters),private::metric_params_
    logical,private::has_metric_params_=.false.
    type(distance_metric),allocatable,private::metric_object_
    type(distance_metric),allocatable::metric_object
    integer :: n_neighbors=5,leaf_size=30
    character(16)::algorithm='auto',fit_method_='brute'
    real(dp)::radius=1
    type(neighbor_query_state),private::query_
    type(csr_matrix),allocatable,private::sparse_x_
    character(16) :: metric='minkowski'
    real(dp) :: p=2
    real(dp), allocatable :: x_(:,:)
    character(16),private::metric_='minkowski'
    real(dp),private::p_=2
    integer::n_features_in_=0,n_samples_fit_=0
  contains
    procedure,private :: neighbors_fit,neighbors_fit_sparse
    generic :: fit=>neighbors_fit,neighbors_fit_sparse
    procedure,private :: neighbors_query,neighbors_query_sparse
    generic :: kneighbors=>neighbors_query,neighbors_query_sparse
    procedure,private::neighbors_query_mutable
    generic::kneighbors_mutable=>neighbors_query_mutable,neighbors_query_sparse
    procedure,private :: radius_query,radius_query_sparse
    generic :: radius_neighbors=>radius_query,radius_query_sparse
    procedure,private :: neighbors_graph,neighbors_graph_sparse
    generic :: kneighbors_graph=>neighbors_graph,neighbors_graph_sparse
    procedure,private :: neighbors_csr_graph,neighbors_csr_graph_sparse
    generic :: kneighbors_graph_csr=>neighbors_csr_graph,neighbors_csr_graph_sparse
    procedure,private :: neighbors_radius_graph,neighbors_radius_graph_sparse
    generic :: radius_neighbors_graph=>neighbors_radius_graph,neighbors_radius_graph_sparse
  end type
  type :: kneighbors_classifier
    type(neighbor_metric_parameters)::metric_params
    type(distance_metric),allocatable::metric_object
    integer :: n_neighbors=5,leaf_size=30
    character(16)::algorithm='auto'
    character(16) :: weights='uniform',metric='minkowski'
    real(dp) :: p=2
    type(nearest_neighbors) :: search_
    integer, allocatable :: y_(:),classes_(:)
    integer,allocatable::y_matrix_(:,:)
    type(label_set),allocatable::classes_multi_(:)
    real(dp),private,allocatable::encoded_y_(:,:)
    logical::outputs_2d_=.false.
    integer::n_features_in_=0,n_outputs_=0,n_samples_fit_=0
  contains
    procedure,private::knc_predict_mutable_dense,knc_predict_mutable_csr
    generic::predict_mutable=>knc_predict_mutable_dense,knc_predict_mutable_csr
    procedure,private::knc_predict_matrix_mutable_dense,knc_predict_matrix_mutable_csr
    generic::predict_matrix_mutable=>knc_predict_matrix_mutable_dense,knc_predict_matrix_mutable_csr
    procedure,private::knc_proba_mutable_dense,knc_proba_mutable_csr
    generic::predict_proba_mutable=>knc_proba_mutable_dense,knc_proba_mutable_csr
    procedure,private::knc_proba_multi_mutable_dense,knc_proba_multi_mutable_csr
    generic::predict_proba_multioutput_mutable=>knc_proba_multi_mutable_dense,knc_proba_multi_mutable_csr
    procedure,private::knc_score_mutable_dense_vector
    procedure,private::knc_score_mutable_dense_matrix
    procedure,private::knc_score_mutable_csr_vector
    procedure,private::knc_score_mutable_csr_matrix
    generic::score_mutable=>knc_score_mutable_dense_vector,knc_score_mutable_dense_matrix,knc_score_mutable_csr_vector,knc_score_mutable_csr_matrix
    procedure,private::knc_query_dense,knc_query_csr
    generic::kneighbors=>knc_query_dense,knc_query_csr
    procedure,private::knc_query_mutable_dense
    generic::kneighbors_mutable=>knc_query_mutable_dense,knc_query_csr
    procedure,private::knc_graph_dense,knc_graph_csr_query
    generic::kneighbors_graph=>knc_graph_dense,knc_graph_csr_query
    procedure,private::knc_csr_graph_dense,knc_csr_graph_csr
    generic::kneighbors_graph_csr=>knc_csr_graph_dense,knc_csr_graph_csr
    procedure :: fit_dense=>knc_fit,fit_matrix=>knc_fit_matrix
    procedure,private::knc_fit_csr,knc_fit_matrix_csr
    generic::fit=>fit_dense,fit_matrix,knc_fit_csr,knc_fit_matrix_csr
    procedure,private::knc_proba,knc_proba_csr
    generic::predict_proba=>knc_proba,knc_proba_csr
    procedure,private::knc_proba_multioutput,knc_proba_multioutput_csr
    generic::predict_proba_multioutput=>knc_proba_multioutput,knc_proba_multioutput_csr
    procedure,private::knc_predict,knc_predict_csr
    generic::predict=>knc_predict,knc_predict_csr
    procedure,private::knc_predict_matrix,knc_predict_matrix_csr
    generic::predict_matrix=>knc_predict_matrix,knc_predict_matrix_csr
    procedure :: score_dense=>knc_score,score_matrix=>knc_score_matrix
    procedure,private::knc_score_csr,knc_score_matrix_csr
    generic::score=>score_dense,score_matrix,knc_score_csr,knc_score_matrix_csr
  end type
  type :: kneighbors_regressor
    type(neighbor_metric_parameters)::metric_params
    type(distance_metric),allocatable::metric_object
    integer :: n_neighbors=5,leaf_size=30
    character(16)::algorithm='auto'
    character(16) :: weights='uniform',metric='minkowski'
    real(dp) :: p=2
    type(nearest_neighbors) :: search_
    real(dp), allocatable :: y_(:),y_matrix_(:,:)
    logical::matrix_target_=.false.
    integer::n_features_in_=0,n_outputs_=0,n_samples_fit_=0
  contains
    procedure,private::knr_query_dense,knr_query_csr
    generic::kneighbors=>knr_query_dense,knr_query_csr
    procedure,private::knr_query_mutable_dense
    generic::kneighbors_mutable=>knr_query_mutable_dense,knr_query_csr
    procedure,private::knr_graph_dense,knr_graph_csr_query
    generic::kneighbors_graph=>knr_graph_dense,knr_graph_csr_query
    procedure,private::knr_csr_graph_dense,knr_csr_graph_csr
    generic::kneighbors_graph_csr=>knr_csr_graph_dense,knr_csr_graph_csr
    procedure :: fit_dense=>knr_fit,fit_matrix=>knr_fit_matrix
    procedure,private::knr_fit_csr,knr_fit_matrix_csr
    generic::fit=>fit_dense,fit_matrix,knr_fit_csr,knr_fit_matrix_csr
    procedure,private::knr_predict,knr_predict_csr
    generic::predict=>knr_predict,knr_predict_csr
    procedure,private::knr_predict_mutable_dense,knr_predict_matrix_mutable_dense
    generic::predict_mutable=>knr_predict_mutable_dense,knr_predict_csr
    generic::predict_matrix_mutable=>knr_predict_matrix_mutable_dense,knr_predict_matrix_csr
    procedure,private::knr_predict_matrix,knr_predict_matrix_csr
    generic::predict_matrix=>knr_predict_matrix,knr_predict_matrix_csr
    procedure :: score_dense=>knr_score,score_matrix=>knr_score_matrix
    procedure,private::knr_score_csr,knr_score_matrix_csr
    generic::score=>score_dense,score_matrix,knr_score_csr,knr_score_matrix_csr
  end type
  type :: radius_neighbors_classifier
    type(neighbor_metric_parameters)::metric_params
    type(neighbor_metric_parameters),private::metric_params_
    logical,private::has_metric_params_=.false.
    type(distance_metric),allocatable,private::metric_object_
    type(distance_metric),allocatable::metric_object
    type(csr_matrix),allocatable,private::sparse_x_
    integer::leaf_size=30
    character(16)::algorithm='auto',fit_method_=''
    type(neighbor_query_state),private::query_
    real(dp) :: radius=1,p=2
    character(16) :: weights='uniform',metric='minkowski'
    logical :: allow_outliers=.false.
    integer :: outlier_label=-1
    integer, allocatable :: classes_(:),y_(:)
    real(dp), allocatable :: x_(:,:)
    character(20)::outlier_mode='legacy'
    integer,allocatable::outlier_labels(:),outlier_label_(:),y_matrix_(:,:)
    type(label_set),allocatable::classes_multi_(:)
    real(dp),private,allocatable::encoded_y_(:,:)
    character(20),private::outlier_mode_='legacy'
    character(16),private::metric_='minkowski'
    real(dp),private::p_=2
    logical::outputs_2d_=.false.
    integer::n_features_in_=0,n_outputs_=0,n_samples_fit_=0
  contains
    procedure,private::rnc_predict_mutable_dense,rnc_predict_mutable_csr
    generic::predict_mutable=>rnc_predict_mutable_dense,rnc_predict_mutable_csr
    procedure,private::rnc_predict_matrix_mutable_dense,rnc_predict_matrix_mutable_csr
    generic::predict_matrix_mutable=>rnc_predict_matrix_mutable_dense,rnc_predict_matrix_mutable_csr
    procedure,private::rnc_proba_mutable_dense,rnc_proba_mutable_csr
    generic::predict_proba_mutable=>rnc_proba_mutable_dense,rnc_proba_mutable_csr
    procedure,private::rnc_proba_multi_mutable_dense,rnc_proba_multi_mutable_csr
    generic::predict_proba_multioutput_mutable=>rnc_proba_multi_mutable_dense,rnc_proba_multi_mutable_csr
    procedure,private::rnc_score_mutable_dense_vector
    procedure,private::rnc_score_mutable_dense_matrix
    procedure,private::rnc_score_mutable_csr_vector
    procedure,private::rnc_score_mutable_csr_matrix
    generic::score_mutable=>rnc_score_mutable_dense_vector,rnc_score_mutable_dense_matrix,rnc_score_mutable_csr_vector,rnc_score_mutable_csr_matrix
    procedure,private::rnc_query_dense,rnc_query_csr
    generic::radius_neighbors=>rnc_query_dense,rnc_query_csr
    procedure,private::rnc_graph_dense,rnc_graph_csr
    generic::radius_neighbors_graph=>rnc_graph_dense,rnc_graph_csr
    procedure :: fit_dense=>radius_classifier_fit,fit_matrix=>radius_classifier_fit_matrix
    procedure,private::radius_classifier_fit_csr,radius_classifier_fit_matrix_csr
    generic::fit=>fit_dense,fit_matrix,radius_classifier_fit_csr,radius_classifier_fit_matrix_csr
    procedure,private::radius_classifier_proba,radius_classifier_proba_csr
    generic::predict_proba=>radius_classifier_proba,radius_classifier_proba_csr
    procedure,private::radius_classifier_proba_multioutput,radius_classifier_proba_multioutput_csr
    generic::predict_proba_multioutput=>radius_classifier_proba_multioutput,radius_classifier_proba_multioutput_csr
    procedure,private::radius_classifier_predict,radius_classifier_predict_csr
    generic::predict=>radius_classifier_predict,radius_classifier_predict_csr
    procedure,private::radius_classifier_predict_matrix,radius_classifier_predict_matrix_csr
    generic::predict_matrix=>radius_classifier_predict_matrix,radius_classifier_predict_matrix_csr
    procedure :: score_dense=>radius_classifier_score,score_matrix=>radius_classifier_score_matrix
    procedure,private::radius_classifier_score_csr,radius_classifier_score_matrix_csr
    generic::score=>score_dense,score_matrix,radius_classifier_score_csr,radius_classifier_score_matrix_csr
  end type
  type :: radius_neighbors_regressor
    type(neighbor_metric_parameters)::metric_params
    type(neighbor_metric_parameters),private::metric_params_
    logical,private::has_metric_params_=.false.
    type(distance_metric),allocatable,private::metric_object_
    type(distance_metric),allocatable::metric_object
    type(csr_matrix),allocatable,private::sparse_x_
    integer::leaf_size=30
    character(16)::algorithm='auto',fit_method_=''
    type(neighbor_query_state),private::query_
    real(dp) :: radius=1,p=2
    character(16) :: weights='uniform',metric='minkowski'
    real(dp), allocatable :: x_(:,:),y_(:),y_matrix_(:,:)
    logical::matrix_target_=.false.
    integer::n_features_in_=0,n_outputs_=0,n_samples_fit_=0
    character(16),private::metric_='minkowski'
    real(dp),private::p_=2
  contains
    procedure,private::rnr_query_dense,rnr_query_csr
    generic::radius_neighbors=>rnr_query_dense,rnr_query_csr
    procedure,private::rnr_graph_dense,rnr_graph_csr
    generic::radius_neighbors_graph=>rnr_graph_dense,rnr_graph_csr
    procedure :: fit_dense=>radius_regressor_fit,fit_matrix=>radius_regressor_fit_matrix
    procedure,private::radius_regressor_fit_csr,radius_regressor_fit_matrix_csr
    generic::fit=>fit_dense,fit_matrix,radius_regressor_fit_csr,radius_regressor_fit_matrix_csr
    procedure,private::radius_regressor_predict,radius_regressor_predict_csr
    generic::predict=>radius_regressor_predict,radius_regressor_predict_csr
    procedure,private::radius_regressor_predict_matrix,radius_regressor_predict_matrix_csr
    generic::predict_matrix=>radius_regressor_predict_matrix,radius_regressor_predict_matrix_csr
    procedure :: score_dense=>radius_regressor_score,score_matrix=>radius_regressor_score_matrix
    procedure,private::radius_regressor_score_csr,radius_regressor_score_matrix_csr
    generic::score=>score_dense,score_matrix,radius_regressor_score_csr,radius_regressor_score_matrix_csr
  end type
  type :: nearest_centroid
    character(16) :: metric='euclidean',prior_mode='uniform'
    real(dp) :: shrink_threshold=0
    integer :: n_features_in_=0
    real(dp), allocatable :: priors(:),class_prior_(:)
    integer, allocatable :: classes_(:)
    real(dp), allocatable :: centroids_(:,:),within_class_std_dev_(:),deviations_(:,:)
  contains
    procedure :: fit=>centroid_fit
    procedure :: decision_function=>centroid_decision
    procedure :: predict_log_proba=>centroid_log_proba
    procedure :: predict_proba=>centroid_proba
    procedure :: predict=>centroid_predict
    procedure :: score=>centroid_score
  end type
  interface kneighbors_graph
    module procedure kn_functional_nearest
    module procedure kn_functional_nearest_auto
    module procedure kn_functional_classifier
    module procedure kn_functional_classifier_auto
    module procedure kn_functional_regressor
    module procedure kn_functional_regressor_auto
  end interface
  interface radius_neighbors_graph
    module procedure rn_functional_nearest
    module procedure rn_functional_nearest_auto
    module procedure rn_functional_classifier
    module procedure rn_functional_classifier_auto
    module procedure rn_functional_regressor
    module procedure rn_functional_regressor_auto
  end interface
contains
  ! Mutable query entry points retain a fitted CSR object's work buffer across
  ! calls. Read-only methods continue to evaluate an owned working snapshot.
  subroutine neighbors_query_mutable(self,x,distances,indices,n_neighbors)
    class(nearest_neighbors),target,intent(inout)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    integer::k
    call require(allocated(self%x_).or.allocated(self%sparse_x_),'nearest_neighbors is not fitted')
    if(present(x))call check_neighbor_x(x,constructor_metric(self%metric,self%metric_object))
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    if(allocated(self%metric_object_).and.self%fit_method_=='brute')then
      if(allocated(self%sparse_x_))then
        call self%query_%kneighbors_from_csr(self%sparse_x_,x,distances,indices,k,metric_state=self%metric_object_)
      else if(same_neighbor_data(self,x))then
        call self%query_%kneighbors(self%x_,distances=distances,indices=indices,n_neighbors=k, &
          exclude_self=.false.,allow_nan=.true.,metric_state=self%metric_object_)
      else
        call self%query_%kneighbors(self%x_,x,distances,indices,k,allow_nan=.true.,metric_state=self%metric_object_)
      end if
    else
      call self%kneighbors(x,distances,indices,k)
    end if
  end subroutine
  subroutine knc_query_mutable_dense(self,x,distances,indices,n_neighbors)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    integer::k
    call require(allocated(self%y_matrix_),'kneighbors_classifier is not fitted')
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    call self%search_%kneighbors_mutable(x,distances,indices,k)
  end subroutine
  subroutine knr_query_mutable_dense(self,x,distances,indices,n_neighbors)
    class(kneighbors_regressor),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    integer::k
    call require(allocated(self%y_matrix_),'kneighbors_regressor is not fitted')
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    call self%search_%kneighbors_mutable(x,distances,indices,k)
  end subroutine
  function knr_predict_matrix_mutable_dense(self,x)result(y)
    class(kneighbors_regressor),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::y(:,:),d(:,:)
    integer,allocatable::ids(:,:)
    call require(allocated(self%y_matrix_),'kneighbors_regressor is not fitted')
    call self%kneighbors_mutable(x,d,ids)
    y=knn_reduce(self%y_matrix_,d,ids,self%weights)
  end function
  function knr_predict_mutable_dense(self,x)result(y)
    class(kneighbors_regressor),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::y(:),matrix(:,:)
    call require(.not.self%matrix_target_,'matrix-target neighbor regression requires predict_matrix_mutable')
    matrix=self%predict_matrix_mutable(x);y=matrix(:,1)
  end function
  function knc_state_predict_matrix(self,x)result(y)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::y(:,:),ids(:,:),sizes(:)
    real(dp),allocatable::d(:,:),codes(:,:)
    integer::j
    if(.not.(allocated(self%search_%sparse_x_).and.allocated(self%search_%metric_object_)))then
      y=self%predict_matrix(x);return
    end if
    if(present(x))call require(self%weights/='uniform'.or.self%outputs_2d_, &
      'scalar uniform class mode requires a named metric')
    call require(allocated(self%y_matrix_),'kneighbors_classifier is not fitted')
    sizes=[(size(self%classes_multi_(j)%values),j=1,self%n_outputs_)]
    call self%kneighbors_mutable(x,d,ids)
    codes=knn_reduce(self%encoded_y_,d,ids,self%weights,sizes,.true.)
    allocate(y(size(codes,1),self%n_outputs_))
    do j=1,self%n_outputs_;y(:,j)=self%classes_multi_(j)%values(int(codes(:,j)));end do
  end function
  function knc_state_predict(self,x)result(y)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::y(:),matrix(:,:)
    call require(.not.self%outputs_2d_,'joint neighbor labels require predict_matrix_mutable')
    matrix=knc_state_predict_matrix(self,x);y=matrix(:,1)
  end function
  function knc_state_proba_multi(self,x)result(prob)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    type(neighbor_probability),allocatable::prob(:)
    real(dp),allocatable::d(:,:),values(:,:)
    integer,allocatable::ids(:,:),sizes(:)
    integer::j,first,last
    if(.not.(allocated(self%search_%sparse_x_).and.allocated(self%search_%metric_object_)))then
      prob=self%predict_proba_multioutput(x);return
    end if
    if(present(x))call require(self%weights/='uniform'.or.self%outputs_2d_, &
      'scalar uniform class mode requires a named metric')
    call require(allocated(self%y_matrix_),'kneighbors_classifier is not fitted')
    sizes=[(size(self%classes_multi_(j)%values),j=1,self%n_outputs_)]
    call self%kneighbors_mutable(x,d,ids);values=knn_reduce(self%encoded_y_,d,ids,self%weights,sizes)
    allocate(prob(self%n_outputs_));first=1
    do j=1,self%n_outputs_
      last=first+sizes(j)-1;prob(j)%classes=self%classes_multi_(j)%values
      prob(j)%values=values(:,first:last);first=last+1
    end do
  end function
  function knc_state_proba(self,x)result(prob)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::prob(:,:)
    type(neighbor_probability),allocatable::all_prob(:)
    call require(.not.self%outputs_2d_,'joint probabilities require predict_proba_multioutput_mutable')
    all_prob=knc_state_proba_multi(self,x);prob=all_prob(1)%values
  end function
  function constructor_metric(metric,metric_object)result(name)
    character(*),intent(in)::metric
    type(distance_metric),optional,intent(in)::metric_object
    character(16)::name
    name=metric;if(present(metric_object))name='__object__'
  end function
  subroutine classifier_parameter_update(params,metric,p,enabled)
    type(neighbor_metric_parameters),intent(inout)::params
    character(*),intent(in)::metric
    real(dp),intent(in)::p
    logical,intent(in)::enabled
    if(enabled.and.metric=='minkowski'.and.params%configured())params%p=p
  end subroutine
  function knc_predict_mutable_dense(self,x)result(value)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::value(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%search_%fit_method_=='brute'.and.self%weights=='uniform'
    update=update.and.present(x)
    if(allocated(self%search_%sparse_x_))update=update.and.size(self%search_%sparse_x_%data)>0
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=knc_state_predict(self,x)
  end function
  function knc_predict_mutable_csr(self,x)result(value)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::value(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%search_%fit_method_=='brute'.and.self%weights=='uniform'
    update=update.and.size(x%data)>0
    if(allocated(self%search_%sparse_x_))update=update.and.size(self%search_%sparse_x_%data)>0
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict(x)
  end function
  function knc_predict_matrix_mutable_dense(self,x)result(value)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::value(:,:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%search_%fit_method_=='brute'.and.self%weights=='uniform'
    update=update.and.present(x)
    if(allocated(self%search_%sparse_x_))update=update.and.size(self%search_%sparse_x_%data)>0
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=knc_state_predict_matrix(self,x)
  end function
  function knc_predict_matrix_mutable_csr(self,x)result(value)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::value(:,:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%search_%fit_method_=='brute'.and.self%weights=='uniform'
    update=update.and.size(x%data)>0
    if(allocated(self%search_%sparse_x_))update=update.and.size(self%search_%sparse_x_%data)>0
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict_matrix(x)
  end function
  function knc_proba_mutable_dense(self,x)result(value)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::value(:,:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%weights=='uniform'
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=knc_state_proba(self,x)
  end function
  function knc_proba_mutable_csr(self,x)result(value)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%weights=='uniform'
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict_proba(x)
  end function
  function knc_proba_multi_mutable_dense(self,x)result(value)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    type(neighbor_probability),allocatable::value(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%weights=='uniform'
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=knc_state_proba_multi(self,x)
  end function
  function knc_proba_multi_mutable_csr(self,x)result(value)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(neighbor_probability),allocatable::value(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%weights=='uniform'
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict_proba_multioutput(x)
  end function
  real(dp)function knc_score_mutable_dense_vector(self,x,y,sample_weight)result(value)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%search_%fit_method_=='brute'.and.self%weights=='uniform'.and.present(x)
    if(allocated(self%search_%sparse_x_))update=update.and.size(self%search_%sparse_x_%data)>0
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=accuracy_score(y,knc_state_predict_matrix(self,x),sample_weight=sample_weight)
  end function
  real(dp)function knc_score_mutable_dense_matrix(self,x,y,sample_weight)result(value)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%search_%fit_method_=='brute'.and.self%weights=='uniform'.and.present(x)
    if(allocated(self%search_%sparse_x_))update=update.and.size(self%search_%sparse_x_%data)>0
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=accuracy_score(y,knc_state_predict_matrix(self,x),sample_weight=sample_weight)
  end function
  real(dp)function knc_score_mutable_csr_vector(self,x,y,sample_weight)result(value)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%search_%fit_method_=='brute'.and.self%weights=='uniform'
    update=update.and.size(x%data)>0
    if(allocated(self%search_%sparse_x_))update=update.and.size(self%search_%sparse_x_%data)>0
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%score(x,y,sample_weight)
  end function
  real(dp)function knc_score_mutable_csr_matrix(self,x,y,sample_weight)result(value)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=self%search_%fit_method_=='brute'.and.self%weights=='uniform'
    update=update.and.size(x%data)>0
    if(allocated(self%search_%sparse_x_))update=update.and.size(self%search_%sparse_x_%data)>0
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%score(x,y,sample_weight)
  end function
  function rnc_predict_mutable_dense(self,x)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::value(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict(x)
  end function
  function rnc_predict_mutable_csr(self,x)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::value(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict(x)
  end function
  function rnc_predict_matrix_mutable_dense(self,x)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::value(:,:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict_matrix(x)
  end function
  function rnc_predict_matrix_mutable_csr(self,x)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::value(:,:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict_matrix(x)
  end function
  function rnc_proba_mutable_dense(self,x)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::value(:,:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict_proba(x)
  end function
  function rnc_proba_mutable_csr(self,x)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict_proba(x)
  end function
  function rnc_proba_multi_mutable_dense(self,x)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    type(neighbor_probability),allocatable::value(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict_proba_multioutput(x)
  end function
  function rnc_proba_multi_mutable_csr(self,x)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(neighbor_probability),allocatable::value(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%predict_proba_multioutput(x)
  end function
  real(dp)function rnc_score_mutable_dense_vector(self,x,y,sample_weight)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%score(x,y,sample_weight)
  end function
  real(dp)function rnc_score_mutable_dense_matrix(self,x,y,sample_weight)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%score(x,y,sample_weight)
  end function
  real(dp)function rnc_score_mutable_csr_vector(self,x,y,sample_weight)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%score(x,y,sample_weight)
  end function
  real(dp)function rnc_score_mutable_csr_matrix(self,x,y,sample_weight)result(value)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    logical::update
    call require(allocated(self%y_matrix_),'neighbor classifier is not fitted')
    update=.true.
    if(allocated(self%metric_object))update=.false.
    call classifier_parameter_update(self%metric_params,self%metric,self%p,update)
    value=self%score(x,y,sample_weight)
  end function
  logical function classmode_available(metric,p,weights,outputs_2d,x,x_csr,sparse_training)result(active)
    character(*),intent(in)::metric,weights
    real(dp),intent(in)::p
    logical,intent(in)::outputs_2d
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::x_csr,sparse_training
    character(16)::name
    name=metric
    if(metric=='minkowski'.and..not.ieee_is_nan(p))then
      if(p==2)name='euclidean'
    end if
    active=weights=='uniform'.and..not.outputs_2d.and.(present(x).or.present(x_csr))
    active=active.and.any(name==[character(16)::'matching','braycurtis','infinity','haversine','seuclidean', &
      'p','minkowski','chebyshev','l2','canberra','cityblock','manhattan','l1','kulsinski'])
    if(present(x_csr))active=active.and.size(x_csr%data)>0
    if(present(sparse_training))active=active.and.size(sparse_training%data)>0
  end function
  subroutine prepare_classmode(query,metric,p,params,training,sparse_training)
    type(neighbor_query_state),intent(out)::query
    character(*),intent(in)::metric
    real(dp),intent(in)::p
    type(neighbor_metric_parameters),intent(in)::params
    real(dp),optional,intent(in)::training(:,:)
    type(csr_matrix),optional,intent(in)::sparse_training
    type(neighbor_metric_parameters)::adjusted
    type(distance_metric)::kernel
    adjusted=params
    if(metric=='minkowski')adjusted%p=p
    kernel=adjusted%kernel(metric,p)
    if(present(sparse_training))then
      call query%fit_csr(sparse_training,kernel)
    else
      call query%fit(training,metric,2._dp,'brute',30,1,metric_object=kernel)
    end if
    call query%classmode_kernel()
  end subroutine
  function classmode_knn(search,targets,k,metric,p,params,class_sizes,vote_mode,x,x_csr)result(values)
    type(nearest_neighbors),intent(in)::search
    real(dp),intent(in)::targets(:,:),p
    integer,intent(in)::k,class_sizes(:)
    character(*),intent(in)::metric
    type(neighbor_metric_parameters),intent(in)::params
    logical,optional,intent(in)::vote_mode
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::x_csr
    type(neighbor_query_state)::query
    real(dp),allocatable::values(:,:),distances(:,:)
    integer,allocatable::indices(:,:)
    call prepare_classmode(query,metric,p,params,search%x_,search%sparse_x_)
    if(allocated(search%sparse_x_))then
      call query%kneighbors_from_csr(search%sparse_x_,x,distances,indices,k,x_csr=x_csr)
    else if(present(x_csr))then
      call query%kneighbors_csr(search%x_,x_csr,distances,indices,k)
    else
      call query%kneighbors(search%x_,x,distances,indices,k)
    end if
    values=knn_reduce(targets,distances,indices,'uniform',class_sizes,vote_mode)
  end function
  function classmode_radius(metric,p,params,radius,training,sparse_training,x,x_csr)result(graph)
    character(*),intent(in)::metric
    real(dp),intent(in)::p,radius
    type(neighbor_metric_parameters),intent(in)::params
    real(dp),optional,intent(in)::training(:,:),x(:,:)
    type(csr_matrix),optional,intent(in)::sparse_training,x_csr
    type(csr_matrix)::graph
    type(neighbor_query_state)::query
    call prepare_classmode(query,metric,p,params,training,sparse_training)
    if(present(sparse_training))then
      graph=query%radius_from_csr(sparse_training,x,radius,x_csr=x_csr)
    else if(present(x_csr))then
      graph=query%radius_graph_csr(training,x_csr,radius)
    else
      graph=query%radius_graph(training,x,radius)
    end if
  end function
  subroutine named_sparse_controls(x,metric,p,params,algorithm,leaf,k,radius,effective)
    type(csr_matrix),intent(in)::x
    character(*),intent(in)::metric,algorithm
    real(dp),intent(in)::p,radius
    type(neighbor_metric_parameters),intent(in)::params
    integer,intent(in)::leaf,k
    character(*),intent(out)::effective
    type(neighbor_metric_parameters)::resolved
    character(16)::name
    real(dp)::power
    call require(.not.ieee_is_nan(p),'neighbor p is NaN')
    call require(p>0,'neighbor p must be positive')
    call params%resolve(metric,p,name,power,resolved)
    if(metric=='minkowski')call require(.not.allocated(params%w),'unsupported sparse weighted Minkowski metric')
    call sparse_neighbor_controls(x,name,power,algorithm,leaf,k,radius,effective)
  end subroutine
  subroutine object_sparse_controls(x,object,p,algorithm,leaf,k,radius)
    type(csr_matrix),intent(in)::x
    type(distance_metric),intent(in)::object
    real(dp),intent(in)::p,radius
    character(*),intent(in)::algorithm
    integer,intent(in)::leaf,k
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'neighbor sparse X must be nonempty')
    call require(all(ieee_is_finite(x%data)),'neighbor sparse X contains NaN or infinity')
    call require(object%type_name()/='Uninitialized','neighbor metric object is uninitialized')
    call require(any(algorithm==[character(16)::'auto','brute','kd_tree','ball_tree']),'unknown neighbor algorithm')
    call require(k>0,'n_neighbors must be positive');call require(leaf>0,'neighbor leaf_size must be positive')
    call require(.not.ieee_is_nan(p),'neighbor p is NaN');call require(p>0,'neighbor p must be positive')
    call require(.not.ieee_is_nan(radius),'neighbor radius is NaN');call require(radius>=0,'neighbor radius must be nonnegative')
  end subroutine
  subroutine copy_metric_object(target,source)
    type(distance_metric),allocatable,intent(inout)::target
    type(distance_metric),optional,intent(in)::source
    if(allocated(target))deallocate(target)
    if(present(source))allocate(target,source=source%parameter_copy())
  end subroutine
  subroutine lle_neighbor_input(self,k,features,indices,allow_sparse)
    ! sklearn NearestNeighbors.fit(existing estimator) retains trees, but its
    ! fresh default metric controls brute-force queries in functional LLE.
    type(nearest_neighbors),intent(in)::self
    integer,intent(in)::k
    logical,intent(in)::allow_sparse
    real(dp),allocatable,intent(out)::features(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    type(nearest_neighbors)::working
    type(csr_matrix)::query
    real(dp),allocatable::distances(:,:)
    integer,allocatable::all_indices(:,:)
    call require(allocated(self%x_).or.allocated(self%sparse_x_),'functional LLE neighbor input is not fitted')
    call require(k>0.and.k<self%n_samples_fit_,'functional LLE requires 0 < n_neighbors < n_samples')
    if(allocated(self%sparse_x_))then
      call require(allow_sparse,'functional LLE sparse neighbor input requires hessian or ltsa')
      features=self%sparse_x_%to_dense()
    else
      features=self%x_
    end if
    if(self%fit_method_=='brute')then
      working%algorithm='brute';working%n_neighbors=k+1
      if(allocated(self%sparse_x_))then
        call working%fit(self%sparse_x_)
      else
        call working%fit(self%x_)
      end if
    else
      working=self
    end if
    if(allocated(working%sparse_x_))then
      query=working%sparse_x_
      call working%kneighbors(query,distances,all_indices,n_neighbors=k+1)
    else
      call working%kneighbors(working%x_,distances,all_indices,n_neighbors=k+1)
    end if
    indices=all_indices(:,2:k+1)
  end subroutine
  subroutine functional_model_parameters(fitted,fit_metric,fit_p,metric,p)
    logical,intent(in)::fitted
    character(*),intent(in)::fit_metric
    real(dp),intent(in)::fit_p
    character(*),optional,intent(in)::metric
    real(dp),optional,intent(in)::p
    character(16)::wanted
    real(dp)::power
    call require(fitted,'functional neighbor graph estimator is not fitted')
    wanted='minkowski';if(present(metric))wanted=metric
    power=2;if(present(p))power=p
    call require(wanted==fit_metric,'functional graph metric differs from fitted estimator parameter')
    call require(.not.ieee_is_nan(power).and..not.ieee_is_nan(fit_p),'functional graph p is NaN')
    call require(power==fit_p,'functional graph p differs from fitted estimator parameter')
  end subroutine
  function kn_functional_nearest(x,n_neighbors,mode,metric,p,include_self)result(graph)
    class(nearest_neighbors),intent(in)::x
    integer,intent(in)::n_neighbors
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    logical,optional,intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    same=.false.;if(present(include_self))same=include_self
    call functional_model_parameters(allocated(x%x_).or.allocated(x%sparse_x_),x%metric,x%p,metric,p)
    graph=nearest_functional_graph(x,n_neighbors,0._dp,.false.,mode,same)
  end function
  function kn_functional_nearest_auto(x,n_neighbors,mode,metric,p,include_self)result(graph)
    class(nearest_neighbors),intent(in)::x
    integer,intent(in)::n_neighbors
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    character(*),intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    call require(include_self=='auto','include_self string must be auto')
    same=.true.;if(present(mode))same=mode=='connectivity'
    call functional_model_parameters(allocated(x%x_).or.allocated(x%sparse_x_),x%metric,x%p,metric,p)
    graph=nearest_functional_graph(x,n_neighbors,0._dp,.false.,mode,same)
  end function
  function kn_functional_classifier(x,n_neighbors,mode,metric,p,include_self)result(graph)
    class(kneighbors_classifier),intent(in)::x
    integer,intent(in)::n_neighbors
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    logical,optional,intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    same=.false.;if(present(include_self))same=include_self
    call functional_model_parameters(allocated(x%search_%x_).or.allocated(x%search_%sparse_x_),x%metric,x%p,metric,p)
    if(allocated(x%search_%sparse_x_))then
      graph=nearest_functional_graph(x%search_,n_neighbors,0._dp,.false.,mode,same)
      return
    end if
    graph=brute_kneighbors_graph(x%search_%x_,n_neighbors,mode=mode,metric=x%search_%metric_, &
      p=x%search_%p_,include_self=same)
  end function
  function kn_functional_classifier_auto(x,n_neighbors,mode,metric,p,include_self)result(graph)
    class(kneighbors_classifier),intent(in)::x
    integer,intent(in)::n_neighbors
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    character(*),intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    call require(include_self=='auto','include_self string must be auto')
    same=.true.;if(present(mode))same=mode=='connectivity'
    call functional_model_parameters(allocated(x%search_%x_).or.allocated(x%search_%sparse_x_),x%metric,x%p,metric,p)
    if(allocated(x%search_%sparse_x_))then
      graph=nearest_functional_graph(x%search_,n_neighbors,0._dp,.false.,mode,same)
      return
    end if
    graph=brute_kneighbors_graph(x%search_%x_,n_neighbors,mode=mode,metric=x%search_%metric_, &
      p=x%search_%p_,include_self=same)
  end function
  function kn_functional_regressor(x,n_neighbors,mode,metric,p,include_self)result(graph)
    class(kneighbors_regressor),intent(in)::x
    integer,intent(in)::n_neighbors
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    logical,optional,intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    same=.false.;if(present(include_self))same=include_self
    call functional_model_parameters(allocated(x%search_%x_).or.allocated(x%search_%sparse_x_),x%metric,x%p,metric,p)
    if(allocated(x%search_%sparse_x_))then
      graph=nearest_functional_graph(x%search_,n_neighbors,0._dp,.false.,mode,same)
      return
    end if
    graph=brute_kneighbors_graph(x%search_%x_,n_neighbors,mode=mode,metric=x%search_%metric_, &
      p=x%search_%p_,include_self=same)
  end function
  function kn_functional_regressor_auto(x,n_neighbors,mode,metric,p,include_self)result(graph)
    class(kneighbors_regressor),intent(in)::x
    integer,intent(in)::n_neighbors
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    character(*),intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    call require(include_self=='auto','include_self string must be auto')
    same=.true.;if(present(mode))same=mode=='connectivity'
    call functional_model_parameters(allocated(x%search_%x_).or.allocated(x%search_%sparse_x_),x%metric,x%p,metric,p)
    if(allocated(x%search_%sparse_x_))then
      graph=nearest_functional_graph(x%search_,n_neighbors,0._dp,.false.,mode,same)
      return
    end if
    graph=brute_kneighbors_graph(x%search_%x_,n_neighbors,mode=mode,metric=x%search_%metric_, &
      p=x%search_%p_,include_self=same)
  end function
  function rn_functional_nearest(x,radius,mode,metric,p,include_self)result(graph)
    class(nearest_neighbors),intent(in)::x
    real(dp),intent(in)::radius
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    logical,optional,intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    same=.false.;if(present(include_self))same=include_self
    call functional_model_parameters(allocated(x%x_).or.allocated(x%sparse_x_),x%metric,x%p,metric,p)
    graph=nearest_functional_graph(x,0,radius,.true.,mode,same)
  end function
  function rn_functional_nearest_auto(x,radius,mode,metric,p,include_self)result(graph)
    class(nearest_neighbors),intent(in)::x
    real(dp),intent(in)::radius
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    character(*),intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    call require(include_self=='auto','include_self string must be auto')
    same=.true.;if(present(mode))same=mode=='connectivity'
    call functional_model_parameters(allocated(x%x_).or.allocated(x%sparse_x_),x%metric,x%p,metric,p)
    graph=nearest_functional_graph(x,0,radius,.true.,mode,same)
  end function
  function rn_functional_classifier(x,radius,mode,metric,p,include_self)result(graph)
    class(radius_neighbors_classifier),intent(in)::x
    real(dp),intent(in)::radius
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    logical,optional,intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    same=.false.;if(present(include_self))same=include_self
    call functional_model_parameters(allocated(x%x_).or.allocated(x%sparse_x_),x%metric,x%p,metric,p)
    if(x%fit_method_/='brute')then
      graph=x%query_%radius_graph(x%x_,radius=radius,exclude_self=.not.same,allow_nan=.true.)
      if(present(mode))call require(mode=='connectivity'.or.mode=='distance','unknown graph mode')
      if(.not.present(mode))then
        graph%data=1
      else if(mode=='connectivity')then
        graph%data=1
      end if
      return
    end if
    if(allocated(x%sparse_x_))then
      graph=radius_fitted_sparse_graph(x%sparse_x_,radius,mode,x%metric_,x%p_,same)
      return
    end if
    graph=brute_radius_neighbors_graph(x%x_,radius,mode=mode,metric=x%metric_, &
      p=x%p_,include_self=same)
  end function
  function rn_functional_classifier_auto(x,radius,mode,metric,p,include_self)result(graph)
    class(radius_neighbors_classifier),intent(in)::x
    real(dp),intent(in)::radius
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    character(*),intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    call require(include_self=='auto','include_self string must be auto')
    same=.true.;if(present(mode))same=mode=='connectivity'
    call functional_model_parameters(allocated(x%x_).or.allocated(x%sparse_x_),x%metric,x%p,metric,p)
    if(x%fit_method_/='brute')then
      graph=x%query_%radius_graph(x%x_,radius=radius,exclude_self=.not.same,allow_nan=.true.)
      if(present(mode))call require(mode=='connectivity'.or.mode=='distance','unknown graph mode')
      if(.not.present(mode))then
        graph%data=1
      else if(mode=='connectivity')then
        graph%data=1
      end if
      return
    end if
    if(allocated(x%sparse_x_))then
      graph=radius_fitted_sparse_graph(x%sparse_x_,radius,mode,x%metric_,x%p_,same)
      return
    end if
    graph=brute_radius_neighbors_graph(x%x_,radius,mode=mode,metric=x%metric_, &
      p=x%p_,include_self=same)
  end function
  function rn_functional_regressor(x,radius,mode,metric,p,include_self)result(graph)
    class(radius_neighbors_regressor),intent(in)::x
    real(dp),intent(in)::radius
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    logical,optional,intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    same=.false.;if(present(include_self))same=include_self
    call functional_model_parameters(allocated(x%x_).or.allocated(x%sparse_x_),x%metric,x%p,metric,p)
    if(x%fit_method_/='brute')then
      graph=x%query_%radius_graph(x%x_,radius=radius,exclude_self=.not.same,allow_nan=.true.)
      if(present(mode))call require(mode=='connectivity'.or.mode=='distance','unknown graph mode')
      if(.not.present(mode))then
        graph%data=1
      else if(mode=='connectivity')then
        graph%data=1
      end if
      return
    end if
    if(allocated(x%sparse_x_))then
      graph=radius_fitted_sparse_graph(x%sparse_x_,radius,mode,x%metric_,x%p_,same)
      return
    end if
    graph=brute_radius_neighbors_graph(x%x_,radius,mode=mode,metric=x%metric_, &
      p=x%p_,include_self=same)
  end function
  function rn_functional_regressor_auto(x,radius,mode,metric,p,include_self)result(graph)
    class(radius_neighbors_regressor),intent(in)::x
    real(dp),intent(in)::radius
    character(*),optional,intent(in)::mode,metric
    real(dp),optional,intent(in)::p
    character(*),intent(in)::include_self
    type(csr_matrix)::graph
    logical::same
    call require(include_self=='auto','include_self string must be auto')
    same=.true.;if(present(mode))same=mode=='connectivity'
    call functional_model_parameters(allocated(x%x_).or.allocated(x%sparse_x_),x%metric,x%p,metric,p)
    if(x%fit_method_/='brute')then
      graph=x%query_%radius_graph(x%x_,radius=radius,exclude_self=.not.same,allow_nan=.true.)
      if(present(mode))call require(mode=='connectivity'.or.mode=='distance','unknown graph mode')
      if(.not.present(mode))then
        graph%data=1
      else if(mode=='connectivity')then
        graph%data=1
      end if
      return
    end if
    if(allocated(x%sparse_x_))then
      graph=radius_fitted_sparse_graph(x%sparse_x_,radius,mode,x%metric_,x%p_,same)
      return
    end if
    graph=brute_radius_neighbors_graph(x%x_,radius,mode=mode,metric=x%metric_, &
      p=x%p_,include_self=same)
  end function
  subroutine neighbors_fit(self,x)
    class(nearest_neighbors),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    character(16)::effective
    real(dp)::power
    self%has_metric_params_=self%metric_params%configured().or.any(self%metric==[character(16)::'seuclidean','mahalanobis'])
    call require(.not.ieee_is_nan(self%radius),'neighbor radius is NaN')
    call require(self%radius>=0,'neighbor radius must be nonnegative')
    if(allocated(self%sparse_x_))deallocate(self%sparse_x_)
    call self%query_%fit(x,self%metric,self%p,self%algorithm,self%leaf_size,self%n_neighbors,metric_object=self%metric_object,metric_params=self%metric_params)
    call copy_metric_object(self%metric_object_,self%metric_object)
    self%x_=x;self%metric_=constructor_metric(self%metric,self%metric_object);self%p_=self%p
    self%p_=self%query_%effective_power()
    if(allocated(self%metric_object))then
      self%metric_params_=neighbor_metric_parameters();self%has_metric_params_=.false.
    else
      call self%metric_params%resolve(self%metric,self%p,effective,power,self%metric_params_)
    end if
    self%n_features_in_=size(x,2);self%n_samples_fit_=size(x,1)
    self%fit_method_=self%query_%fit_method()
  end subroutine
  logical function same_neighbor_data(self,x)result(same)
    class(nearest_neighbors),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    same=.false.
    if(.not.present(x))return
    if(.not.allocated(self%x_))return
    if(any(shape(x)/=shape(self%x_)))return
    if(.not.is_contiguous(x))return
    same=c_associated(c_loc(x(1,1)),c_loc(self%x_(1,1)))
  end function
  subroutine neighbors_query(self,x,distances,indices,n_neighbors)
    class(nearest_neighbors),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    call dense_neighbor_query(self,x,distances,indices,n_neighbors,constructor_metric(self%metric,self%metric_object))
  end subroutine
  subroutine dense_neighbor_query(self,x,distances,indices,n_neighbors,validation_metric)
    class(nearest_neighbors),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    type(distance_metric)::working
    integer::k
    character(*),intent(in)::validation_metric
    call require(allocated(self%x_).or.allocated(self%sparse_x_),'nearest_neighbors is not fitted')
    if(present(x))call check_neighbor_x(x,validation_metric)
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    if(allocated(self%sparse_x_))then
      if(allocated(self%metric_object_))then
        working=self%metric_object_
        call self%query_%kneighbors_from_csr(self%sparse_x_,x,distances,indices,k,metric_state=working)
      else
        call check_sparse_named_params(self)
        call sparse_kneighbors(self%sparse_x_,x,distances,indices,k,sparse_metric(self),self%p_)
      end if
      return
    end if
    if(same_neighbor_data(self,x))then
      call self%query_%kneighbors(self%x_,distances=distances,indices=indices,n_neighbors=k,exclude_self=.false.,allow_nan=.true.)
    else
      call self%query_%kneighbors(self%x_,x,distances,indices,k,allow_nan=.true.)
    end if
  end subroutine
  function neighbors_radius_graph(self,x,radius,mode,sort_results)result(graph)
    class(nearest_neighbors),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),optional,intent(in)::radius
    character(*),optional,intent(in)::mode
    logical,optional,intent(in)::sort_results
    logical::sorted
    type(csr_matrix)::graph
    real(dp)::r
    character(16)::kind
    call require(allocated(self%x_).or.allocated(self%sparse_x_),'nearest_neighbors is not fitted')
    if(present(x))call check_neighbor_x(x,constructor_metric(self%metric,self%metric_object))
    r=self%radius;if(present(radius))r=radius
    kind='connectivity';if(present(mode))kind=mode
    call require(kind=='connectivity'.or.kind=='distance','unknown graph mode')
    sorted=.false.;if(present(sort_results))sorted=sort_results.and.kind=='distance'
    if(allocated(self%sparse_x_))call require(.not.allocated(self%metric_object_), &
      'brute radius queries require a named metric')
    if(allocated(self%sparse_x_))then
      call check_sparse_named_params(self)
      graph=sparse_radius_graph(self%sparse_x_,x,r,sparse_metric(self),sorted,self%p_)
      if(kind=='connectivity')graph%data=1
      return
    end if
    if(same_neighbor_data(self,x))then
      graph=self%query_%radius_graph(self%x_,radius=r,exclude_self=.false.,sort_results=sorted,allow_nan=.true.)
    else
      graph=self%query_%radius_graph(self%x_,x,r,sort_results=sorted,allow_nan=.true.)
    end if
    if(kind=='connectivity')graph%data=1
  end function
  function radius_query(self,x,radius)result(mask)
    class(nearest_neighbors),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),optional,intent(in)::radius
    logical,allocatable::mask(:,:)
    type(csr_matrix)::graph
    integer::i
    graph=self%radius_neighbors_graph(x,radius)
    allocate(mask(graph%n_rows,graph%n_cols));mask=.false.
    do i=1,graph%n_rows
      mask(i,graph%indices(graph%indptr(i):graph%indptr(i+1)-1))=.true.
    end do
  end function
  function neighbor_knn_csr(d,idx,n,mode)result(graph)
    real(dp),intent(in)::d(:,:)
    integer,intent(in)::idx(:,:),n
    character(*),optional,intent(in)::mode
    type(csr_matrix)::graph
    integer::i,m,k
    character(16)::kind
    kind='connectivity';if(present(mode))kind=mode
    call require(kind=='connectivity'.or.kind=='distance','unknown graph mode')
    m=size(d,1);k=size(d,2)
    call require(all(idx>=1).and.all(idx<=n),'neighbor graph contains missing neighbor indices')
    call require(int(m,int64)*k<huge(1),'neighbor graph exceeds integer capacity')
    graph%n_rows=m;graph%n_cols=n;graph%indptr=[(1+i*k,i=0,m)]
    graph%indices=reshape(transpose(idx),[m*k]);graph%data=reshape(transpose(d),[m*k])
    if(kind=='connectivity')graph%data=1
  end function
  function neighbors_csr_graph(self,x,mode,n_neighbors)result(graph)
    class(nearest_neighbors),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    type(csr_matrix)::graph
    real(dp),allocatable::d(:,:)
    integer,allocatable::idx(:,:)
    call self%kneighbors(x,d,idx,n_neighbors)
    graph=neighbor_knn_csr(d,idx,self%n_samples_fit_,mode)
  end function
  function neighbors_graph(self,x,mode,n_neighbors)result(graph)
    class(nearest_neighbors),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    real(dp),allocatable::graph(:,:)
    type(csr_matrix)::sparse
    sparse=self%kneighbors_graph_csr(x,mode,n_neighbors);graph=sparse%to_dense()
  end function
  function nearest_functional_graph(self,k,radius,by_radius,mode,include_self)result(graph)
    class(nearest_neighbors),intent(in)::self
    integer,intent(in)::k
    real(dp),intent(in)::radius
    logical,intent(in)::by_radius,include_self
    character(*),optional,intent(in)::mode
    type(csr_matrix)::graph
    real(dp),allocatable::d(:,:)
    integer,allocatable::idx(:,:)
    character(16)::kind
    kind='connectivity';if(present(mode))kind=mode
    call require(kind=='connectivity'.or.kind=='distance','invalid functional graph mode')
    if(allocated(self%sparse_x_))then
      if(by_radius)then
        graph=radius_fitted_sparse_graph(self%sparse_x_,radius,kind,self%metric_,self%p_,include_self)
      else if(sparse_metric(self)=='cosine')then
        call sparse_training_kneighbors(self%sparse_x_,d,idx,k,'cosine',include_self,self%p_)
        graph=neighbor_knn_csr(d,idx,self%n_samples_fit_,kind)
      else
        graph=kneighbors_graph(self%sparse_x_,k,mode=kind,metric=self%metric_,p=self%p_,include_self=include_self)
      end if
      return
    end if
    if(by_radius)then
      call require(.not.ieee_is_nan(radius),'functional graph radius is NaN')
      call require(radius>=0,'functional graph radius must be nonnegative')
      graph=self%query_%radius_graph(self%x_,radius=radius,exclude_self=.not.include_self)
      if(kind=='connectivity')graph%data=1
    else
      call self%query_%kneighbors(self%x_,distances=d,indices=idx,n_neighbors=k,exclude_self=.not.include_self)
      graph=neighbor_knn_csr(d,idx,self%n_samples_fit_,kind)
    end if
  end function
  subroutine knc_fit(self,x,y)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    call knc_fit_matrix(self,x,reshape(y,[size(y),1]))
  end subroutine
  subroutine knc_fit_matrix(self,x,y)
    class(kneighbors_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    integer::i,j
    call check_neighbor_x(x,constructor_metric(self%metric,self%metric_object),size(y,1));call require(size(y,2)>0,'neighbor classification needs target columns')
    call regression_parameters(x,self%metric,self%p,self%weights,self%metric_object,self%algorithm)
    self%search_%n_neighbors=self%n_neighbors; self%search_%metric=self%metric; self%search_%p=self%p
    self%search_%algorithm=self%algorithm;self%search_%leaf_size=self%leaf_size
    call copy_metric_object(self%search_%metric_object,self%metric_object)
    self%search_%metric_params=self%metric_params
    call self%search_%fit(x)
    self%y_matrix_=y;self%outputs_2d_=size(y,2)>1
    self%n_features_in_=size(x,2);self%n_outputs_=size(y,2);self%n_samples_fit_=size(x,1)
    if(allocated(self%classes_multi_))deallocate(self%classes_multi_)
    allocate(self%classes_multi_(size(y,2)))
    self%encoded_y_=real(y,dp)
    do j=1,size(y,2)
      self%classes_multi_(j)%values=unique_labels(y(:,j))
      do i=1,size(y,1)
        self%encoded_y_(i,j)=real(label_index(self%classes_multi_(j)%values,y(i,j)),dp)
      end do
    end do
    if(allocated(self%y_))deallocate(self%y_)
    if(allocated(self%classes_))deallocate(self%classes_)
    if(.not.self%outputs_2d_)then
      self%y_=y(:,1);self%classes_=self%classes_multi_(1)%values
    end if
  end subroutine
  function get_weights(d,kind) result(w)
    real(dp), intent(in) :: d(:)
    character(*), intent(in) :: kind
    real(dp) :: w(size(d))
    select case(trim(kind))
    case('uniform'); w=1
    case('distance')
      if(any(d==0)) then
        w=merge(1._dp,0._dp,d==0)
      else
        w=1/d
      end if
    case default; call require(.false.,'unknown neighbor weights')
    end select
  end function
  function knc_proba(self,x) result(prob)
    class(kneighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::prob(:,:)
    type(neighbor_probability),allocatable::all_prob(:)
    call require(.not.self%outputs_2d_,'joint neighbor probabilities require predict_proba_multioutput')
    all_prob=self%predict_proba_multioutput(x);prob=all_prob(1)%values
  end function
  function knc_proba_multioutput(self,x)result(prob)
    class(kneighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    type(neighbor_probability),allocatable::prob(:)
    real(dp),allocatable::flat(:,:)
    integer,allocatable::class_sizes(:)
    integer::j,first,last
    if(present(x))call require(.not.(self%search_%fit_method_=='brute'.and.allocated(self%search_%metric_object_).and.self%weights=='uniform'.and..not.self%outputs_2d_), &
      'scalar uniform class mode requires a named metric')
    call require(allocated(self%y_matrix_),'kneighbors_classifier is not fitted')
    class_sizes=[(size(self%classes_multi_(j)%values),j=1,self%n_outputs_)]
    if(self%search_%fit_method_=='brute'.and.self%search_%has_metric_params_.and.classmode_available(self%metric,self%p,self%weights,self%outputs_2d_,x=x,sparse_training=self%search_%sparse_x_))then
      flat=classmode_knn(self%search_,self%encoded_y_,self%n_neighbors,self%metric,self%p,self%metric_params,class_sizes,x=x)
    else if(self%search_%fit_method_/='brute'.or.any(self%search_%metric_==[character(16)::'p','infinity']).or.allocated(self%search_%sparse_x_).or.allocated(self%search_%metric_object_).or.self%search_%has_metric_params_.or. &
      any(self%search_%metric_==extended_supervised_metrics).or. &
      self%metric=='nan_euclidean')then
      flat=knn_predict_dense(self%search_,self%encoded_y_,self%weights,self%n_neighbors,x,class_sizes,validation_metric=constructor_metric(self%metric,self%metric_object))
    else
      flat=regression_predict(self%search_%x_,self%encoded_y_,self%search_%metric,self%search_%p, &
      self%weights,self%n_neighbors,0._dp,.false.,x,class_sizes)
    end if
    allocate(prob(self%n_outputs_));first=1
    do j=1,self%n_outputs_
      last=first+class_sizes(j)-1
      prob(j)%classes=self%classes_multi_(j)%values;prob(j)%values=flat(:,first:last);first=last+1
    end do
  end function
  function knc_predict(self,x) result(y)
    class(kneighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::y(:),matrix(:,:)
    call require(.not.self%outputs_2d_,'joint neighbor labels require predict_matrix')
    matrix=self%predict_matrix(x);y=matrix(:,1)
  end function
  function knc_predict_matrix(self,x)result(y)
    class(kneighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::y(:,:),class_sizes(:)
    real(dp),allocatable::codes(:,:)
    integer::j
    if(present(x))call require(.not.(self%search_%fit_method_=='brute'.and.allocated(self%search_%metric_object_).and.self%weights=='uniform'.and..not.self%outputs_2d_), &
      'scalar uniform class mode requires a named metric')
    call require(allocated(self%y_matrix_),'kneighbors_classifier is not fitted')
    class_sizes=[(size(self%classes_multi_(j)%values),j=1,self%n_outputs_)]
    if(self%search_%fit_method_=='brute'.and.self%search_%has_metric_params_.and.classmode_available(self%metric,self%p,self%weights,self%outputs_2d_,x=x,sparse_training=self%search_%sparse_x_))then
      codes=classmode_knn(self%search_,self%encoded_y_,self%n_neighbors,self%metric,self%p,self%metric_params,class_sizes,vote_mode=.true.,x=x)
    else if(self%search_%fit_method_/='brute'.or.any(self%search_%metric_==[character(16)::'p','infinity']).or.allocated(self%search_%sparse_x_).or.allocated(self%search_%metric_object_).or.self%search_%has_metric_params_.or. &
      any(self%search_%metric_==extended_supervised_metrics).or. &
      self%metric=='nan_euclidean')then
      codes=knn_predict_dense(self%search_,self%encoded_y_,self%weights,self%n_neighbors,x,class_sizes,.true.,validation_metric=constructor_metric(self%metric,self%metric_object))
    else
      codes=regression_predict(self%search_%x_,self%encoded_y_,self%search_%metric,self%search_%p, &
      self%weights,self%n_neighbors,0._dp,.false.,x,class_sizes,.true.)
    end if
    allocate(y(size(codes,1),self%n_outputs_))
    do j=1,self%n_outputs_
      y(:,j)=self%classes_multi_(j)%values(int(codes(:,j)))
    end do
  end function
  real(dp)function knc_score(self,x,y,sample_weight)result(v)
    class(kneighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    integer,intent(in)::y(:)
    v=accuracy_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  real(dp)function knc_score_matrix(self,x,y,sample_weight)result(v)
    class(kneighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    integer,intent(in)::y(:,:)
    v=accuracy_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  ! Regression prediction follows sklearn 1.6.1 neighbors/_regression.py and
  ! _base.py (BSD). Owned matrix targets and streaming adapters are native MIT.
  recursive real(dp)function neighbor_sum(a)result(value)
    real(dp),intent(in)::a(:)
    real(dp)::lane(8)
    integer::n,i,whole,half
    n=size(a);value=-0._dp
    if(n<8)then
      do i=1,n
        value=value+a(i)
      end do
    else if(n<=128)then
      lane=a(:8);whole=n-mod(n,8)
      do i=9,whole,8
        lane=lane+a(i:i+7)
      end do
      value=((lane(1)+lane(2))+(lane(3)+lane(4)))+((lane(5)+lane(6))+(lane(7)+lane(8)))
      do i=whole+1,n
        value=value+a(i)
      end do
    else
      half=n/2;half=half-mod(half,8);value=neighbor_sum(a(:half))+neighbor_sum(a(half+1:))
    end if
  end function
  subroutine regression_parameters(x,metric,p,weights,metric_object,algorithm)
    real(dp),intent(in)::x(:,:),p
    character(*),intent(in)::metric,weights
    type(distance_metric),optional,intent(in)::metric_object
    character(*),optional,intent(in)::algorithm
    logical::tree_alias
    tree_alias=.false.
    if(present(algorithm))tree_alias=algorithm/='brute'.and.any(metric==[character(16)::'p','infinity'])
    call check_neighbor_x(x,constructor_metric(metric,metric_object))
    call require(weights=='uniform'.or.weights=='distance','unknown neighbor weights')
    call require(present(metric_object).or.tree_alias.or.any(metric==[character(16)::'minkowski','euclidean','sqeuclidean','l2','manhattan', &
      'cityblock','l1','chebyshev','cosine','precomputed','seuclidean','mahalanobis']).or.any(metric==extended_supervised_metrics), &
      'unsupported neighbor regression metric')
    call require(.not.ieee_is_nan(p),'neighbor regression p is NaN')
    call require(p>0,'neighbor regression p must be positive')
    if(metric=='precomputed'.and..not.present(metric_object))then
      call require(size(x,1)==size(x,2),'precomputed neighbor fit must be square')
      call require(all(x>=0),'precomputed neighbor distances must be nonnegative')
    end if
  end subroutine
  function regression_average(targets,d,weights,knn)result(value)
    real(dp),intent(in)::targets(:,:),d(:)
    character(*),intent(in)::weights
    logical,intent(in)::knn
    real(dp)::value(size(targets,2)),w(size(d)),denom
    logical::infmask(size(d))
    integer::i,j
    if(weights=='uniform')then
      if(size(targets,2)==1)then
        value(1)=neighbor_sum(targets(:,1))/size(d)
      else
        value=0
        do i=1,size(d)
          value=value+targets(i,:)
        end do
        value=value/size(d)
      end if
      return
    end if
    call require(weights=='distance','unknown neighbor weights')
    if(knn)then
      w=1/d;infmask=.not.ieee_is_finite(w).and..not.ieee_is_nan(w)
      if(any(infmask))w=merge(1._dp,0._dp,infmask)
    else if(any(d==0))then
      w=merge(1._dp,0._dp,d==0)
    else
      w=1/d
    end if
    denom=neighbor_sum(w)
    if(knn.or.size(targets,2)==1)then
      do j=1,size(value)
        value(j)=neighbor_sum(w*targets(:,j))/denom
      end do
    else
      value=0
      do i=1,size(d)
        value=value+w(i)*targets(i,:)
      end do
      value=value/denom
    end if
  end function
  function classification_reduce(codes,d,weights,class_sizes,mode,by_radius)result(value)
    real(dp),intent(in)::codes(:,:),d(:)
    character(*),intent(in)::weights
    integer,intent(in)::class_sizes(:)
    logical,intent(in)::mode,by_radius
    real(dp),allocatable::value(:),votes(:)
    real(dp)::w(size(d)),normalizer
    logical::infmask(size(d))
    integer::i,j,c,first
    w=1
    if(weights=='distance')then
      if(by_radius)then
        if(any(d==0))then
          w=merge(1._dp,0._dp,d==0)
        else
          w=1/d
        end if
      else
        w=1/d;infmask=.not.ieee_is_finite(w).and..not.ieee_is_nan(w)
        if(any(infmask))w=merge(1._dp,0._dp,infmask)
      end if
    end if
    if(.not.by_radius)call require(any(w/=0),'all neighbors have zero weights')
    if(mode)then
      allocate(value(size(class_sizes)))
    else
      allocate(value(sum(class_sizes)))
    end if
    first=1
    do j=1,size(class_sizes)
      allocate(votes(class_sizes(j)));votes=0
      if(mode)then
        ! weighted_mode reduces a masked row per class, separately from the
        ! sequential additions used by predict_proba.
        ! Source starts from encoded class zero and propagates NaN counts
        ! through maximum. A maxloc reduction can choose a different class.
        value(j)=1;normalizer=0
        do c=1,class_sizes(j)
          votes(c)=neighbor_sum(merge(w,0._dp,int(codes(:,j))==c))
          if(votes(c)>normalizer)value(j)=real(c,dp)
          if(ieee_is_nan(votes(c)).or.ieee_is_nan(normalizer))then
            normalizer=ieee_value(0._dp,ieee_quiet_nan)
          else
            normalizer=max(votes(c),normalizer)
          end if
        end do
      else
        do i=1,size(d)
          c=int(codes(i,j));votes(c)=votes(c)+w(i)
        end do
        normalizer=neighbor_sum(votes)
        if(by_radius)then
          if(normalizer==0)normalizer=1
        end if
        value(first:first+class_sizes(j)-1)=votes/normalizer
        first=first+class_sizes(j)
      end if
      deallocate(votes)
    end do
  end function
  function regression_predict(training,targets,metric,p,weights,k,radius,by_radius,x, &
      class_sizes,vote_mode,empty_neighbors)result(prediction)
    real(dp),intent(in)::training(:,:),targets(:,:),p,radius
    character(*),intent(in)::metric,weights
    integer,intent(in)::k
    logical,intent(in)::by_radius
    real(dp),optional,intent(in)::x(:,:)
    integer,optional,intent(in)::class_sizes(:)
    logical,optional,intent(in)::vote_mode
    logical,allocatable,optional,intent(out)::empty_neighbors(:)
    real(dp),allocatable::prediction(:,:),dist(:,:),selected_distances(:)
    integer,allocatable::ids(:)
    logical,allocatable::keep(:)
    type(pairwise_distance_iterator)::state
    type(distance_chunk)::chunk
    character(16)::kind
    logical::self_query,available,modes(size(ieee_all)),flags(size(ieee_all)),mode
    integer::n,m,first,i,row,j,take,span,blockrow,trainrow,qrow,count_rows,outputs,distance_kind
    n=size(training,1);self_query=.not.present(x);m=n
    call require(weights=='uniform'.or.weights=='distance','unknown neighbor weights')
    if(present(x))then
      call check_x(x);m=size(x,1)
      call require(size(x,2)==size(training,2),'neighbor regression query feature count mismatch')
      if(metric=='precomputed')call require(all(x>=0),'precomputed neighbor distances must be nonnegative')
    end if
    if(.not.by_radius)then
      call require(k>0,'n_neighbors must be positive')
      call require(k<=n,'n_neighbors exceeds available training neighbors')
      if(self_query)call require(k<n,'training prediction needs fewer neighbors than training samples')
      take=k;if(self_query)take=k+1
    else
      call require(.not.ieee_is_nan(radius),'radius is NaN')
      call require(radius>=0,'radius must be nonnegative')
    end if
    call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
    call ieee_set_halting_mode(ieee_all,.false.)
    mode=.false.;if(present(vote_mode))mode=vote_mode
    outputs=size(targets,2)
    if(present(class_sizes))then
      if(.not.mode)outputs=sum(class_sizes)
    end if
    allocate(prediction(m,outputs))
    if(present(empty_neighbors))allocate(empty_neighbors(m))
    kind=metric
    if(kind=='minkowski')then
      if(p==1)kind='manhattan'
      if(p==2)kind='euclidean'
      if(.not.ieee_is_finite(p))kind='chebyshev'
    end if
    if(metric=='precomputed')then
      dist=training;if(present(x))dist=x
      first=0;call apply_block(dist,first)
    else if(kind=='euclidean'.or.kind=='l2'.or.kind=='sqeuclidean'.or.(kind=='minkowski'.and..not.by_radius))then
      ! Neighbor reductions use ordered row norms, rather than the general
      ! pairwise GEMM path. Keep exact zero geometry for coincident rows.
      span=max(1,min(m,1048576/n))
      distance_kind=1
      if(kind=='l2'.and..not.by_radius)distance_kind=3
      if(kind=='minkowski')distance_kind=6
      do first=0,m-1,span
        count_rows=min(span,m-first)
        if(allocated(dist))deallocate(dist)
        allocate(dist(count_rows,n))
        do trainrow=1,n
          do blockrow=1,count_rows
            qrow=first+blockrow
            if(present(x))then
              dist(blockrow,trainrow)=row_distance(x(qrow,:),training(trainrow,:),distance_kind,p,.false.,.false.,.false.)
            else
              dist(blockrow,trainrow)=row_distance(training(qrow,:),training(trainrow,:),distance_kind,p,.false.,.false.,.false.)
            end if
            if(by_radius.and.kind/='sqeuclidean')dist(blockrow,trainrow)=sqrt(dist(blockrow,trainrow))
          end do
        end do
        call apply_block(dist,first)
      end do
    else
      if(present(x))then
        if(kind=='minkowski')then
          state=pairwise_distances_chunked(x,training,kind,working_memory=8._dp,p=p)
        else
          state=pairwise_distances_chunked(x,training,kind,working_memory=8._dp)
        end if
      else
        if(kind=='minkowski')then
          state=pairwise_distances_chunked(training,metric=kind,working_memory=8._dp,p=p)
        else
          state=pairwise_distances_chunked(training,metric=kind,working_memory=8._dp)
        end if
      end if
      do
        available=state%next(chunk);if(.not.available)exit
        call apply_block(chunk%distance%values,chunk%distance%start)
      end do
    end if
    call ieee_set_flag(ieee_all,flags);call ieee_set_halting_mode(ieee_all,modes)
  contains
    subroutine apply_block(d,start)
      real(dp),intent(in)::d(:,:)
      integer,intent(in)::start
      do i=1,size(d,1)
        row=start+i
        if(by_radius)then
          keep=d(i,:)<=radius
          if(self_query)keep(row)=.false.
          ids=pack([(j,j=1,n)],keep)
          selected_distances=d(i,ids)
        else
          if(kind=='cosine'.or.kind=='precomputed')then
            ids=pairwise_knn_order(d(i,:),take)
            selected_distances=d(i,ids)
          else
            selected_distances=d(i,:take)
            ids=argkmin_order(d(i,:),take,m,selected_distances)
          end if
          if(self_query)then
            keep=ids/=row
            if(all(keep))keep(1)=.false.
            ids=pack(ids,keep)
            selected_distances=pack(selected_distances,keep)
          end if
        end if
        if(.not.by_radius)then
          if(kind=='euclidean'.or.kind=='l2')selected_distances=sqrt(max(selected_distances,0._dp))
          if(kind=='minkowski')selected_distances=max(selected_distances,0._dp)**(1._dp/p)
        end if
        if(present(empty_neighbors))empty_neighbors(row)=size(ids)==0
        if(size(ids)==0)then
          if(present(class_sizes).and.by_radius)then
            prediction(row,:)=0
          else
            prediction(row,:)=ieee_value(0._dp,ieee_quiet_nan)
          end if
        else if(present(class_sizes))then
          prediction(row,:)=classification_reduce(targets(ids,:),selected_distances,weights,class_sizes,mode,by_radius)
        else
          prediction(row,:)=regression_average(targets(ids,:),selected_distances,weights,.not.by_radius)
        end if
      end do
    end subroutine
  end function
  subroutine knr_fit(self,x,y)
    class(kneighbors_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call knr_fit_common(self,x,reshape(y,[size(y),1]),.false.)
  end subroutine
  subroutine knr_fit_matrix(self,x,y)
    class(kneighbors_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    call knr_fit_common(self,x,y,.true.)
  end subroutine
  subroutine knr_fit_common(self,x,y,matrix_target)
    class(kneighbors_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    logical,intent(in)::matrix_target
    call check_neighbor_x(x,constructor_metric(self%metric,self%metric_object),size(y,1));call check_x(y)
    call regression_parameters(x,self%metric,self%p,self%weights,self%metric_object,self%algorithm)
    self%search_%n_neighbors=self%n_neighbors;self%search_%metric=self%metric;self%search_%p=self%p
    self%search_%algorithm=self%algorithm;self%search_%leaf_size=self%leaf_size
    call copy_metric_object(self%search_%metric_object,self%metric_object)
    self%search_%metric_params=self%metric_params
    call self%search_%fit(x)
    self%y_matrix_=y;self%matrix_target_=matrix_target
    self%n_outputs_=size(y,2);self%n_features_in_=size(x,2);self%n_samples_fit_=size(x,1)
    if(allocated(self%y_))deallocate(self%y_)
    if(.not.matrix_target)self%y_=y(:,1)
  end subroutine
  function knr_predict_matrix(self,x)result(y)
    class(kneighbors_regressor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::y(:,:)
    call require(allocated(self%y_matrix_),'kneighbors_regressor is not fitted')
    if(self%search_%fit_method_/='brute'.or.any(self%search_%metric_==[character(16)::'p','infinity']).or.allocated(self%search_%sparse_x_).or.allocated(self%search_%metric_object_).or.self%search_%has_metric_params_.or. &
      any(self%search_%metric_==extended_supervised_metrics).or. &
      self%metric=='nan_euclidean')then
      y=knn_predict_dense(self%search_,self%y_matrix_,self%weights,self%n_neighbors,x,validation_metric=constructor_metric(self%metric,self%metric_object))
    else
      y=regression_predict(self%search_%x_,self%y_matrix_,self%search_%metric,self%search_%p, &
      self%weights,self%n_neighbors,0._dp,.false.,x)
    end if
  end function
  function knr_predict(self,x)result(y)
    class(kneighbors_regressor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::y(:),matrix(:,:)
    call require(.not.self%matrix_target_,'matrix-target neighbor regression requires predict_matrix')
    matrix=self%predict_matrix(x);y=matrix(:,1)
  end function
  real(dp)function knr_score(self,x,y,sample_weight)result(v)
    class(kneighbors_regressor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    real(dp),intent(in)::y(:)
    v=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  real(dp)function knr_score_matrix(self,x,y,sample_weight)result(v)
    class(kneighbors_regressor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    real(dp),intent(in)::y(:,:)
    v=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  subroutine radius_classifier_fit(self,x,y)
    class(radius_neighbors_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    call radius_classifier_fit_matrix(self,x,reshape(y,[size(y),1]))
  end subroutine
  subroutine radius_classifier_fit_matrix(self,x,y)
    class(radius_neighbors_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    integer::i,j,c
    integer,allocatable::counts(:)
    logical::enabled
    call check_neighbor_x(x,constructor_metric(self%metric,self%metric_object),size(y,1));call require(size(y,2)>0,'radius classification needs target columns')
    call regression_parameters(x,self%metric,self%p,self%weights,self%metric_object,self%algorithm)
    call require(.not.ieee_is_nan(self%radius),'radius is NaN')
    call require(self%radius>=0,'radius must be nonnegative')
    call require(any(self%outlier_mode==[character(20)::'legacy','error','label','most_frequent']), &
      'unknown radius outlier mode')
    call self%query_%fit(x,self%metric,self%p,self%algorithm,self%leaf_size,1, &
      metric_object=self%metric_object,metric_params=self%metric_params,radius_only=.true.)
    self%fit_method_=self%query_%fit_method()
    if(allocated(self%sparse_x_))deallocate(self%sparse_x_)
    call copy_metric_object(self%metric_object_,self%metric_object)
    self%metric_params_=self%metric_params
    self%has_metric_params_=self%metric_params%configured().or.any(self%metric==[character(16)::'seuclidean','mahalanobis'])
    if(allocated(self%metric_object))then
      self%metric_params_=neighbor_metric_parameters();self%has_metric_params_=.false.
    end if
    self%x_=x;self%y_matrix_=y;self%metric_=constructor_metric(self%metric,self%metric_object);self%p_=self%query_%effective_power()
    self%outputs_2d_=size(y,2)>1;self%n_outputs_=size(y,2)
    self%n_features_in_=size(x,2);self%n_samples_fit_=size(x,1)
    self%outlier_mode_=self%outlier_mode
    if(allocated(self%classes_multi_))deallocate(self%classes_multi_)
    allocate(self%classes_multi_(self%n_outputs_));self%encoded_y_=real(y,dp)
    do j=1,self%n_outputs_
      self%classes_multi_(j)%values=unique_labels(y(:,j))
      do i=1,size(y,1)
        self%encoded_y_(i,j)=real(label_index(self%classes_multi_(j)%values,y(i,j)),dp)
      end do
    end do
    if(allocated(self%classes_))deallocate(self%classes_)
    if(allocated(self%y_))deallocate(self%y_)
    if(.not.self%outputs_2d_)then
      self%classes_=self%classes_multi_(1)%values;self%y_=y(:,1)
    end if
    if(allocated(self%outlier_label_))deallocate(self%outlier_label_)
    enabled=self%outlier_mode_=='label'.or.self%outlier_mode_=='most_frequent'
    if(self%outlier_mode_=='legacy')enabled=self%allow_outliers
    if(enabled)then
      allocate(self%outlier_label_(self%n_outputs_));self%outlier_label_=self%outlier_label
      if(self%outlier_mode_=='most_frequent')then
        do j=1,self%n_outputs_
          counts=[(count(y(:,j)==self%classes_multi_(j)%values(c)),c=1,size(self%classes_multi_(j)%values))]
          self%outlier_label_(j)=self%classes_multi_(j)%values(maxloc(counts,dim=1))
        end do
      else if(allocated(self%outlier_labels))then
        call require(size(self%outlier_labels)==self%n_outputs_,'outlier label count differs from target count')
        self%outlier_label_=self%outlier_labels
      end if
    end if
  end subroutine
  subroutine radius_outlier_labels(self,labels,enabled)
    class(radius_neighbors_classifier),intent(in)::self
    integer,allocatable,intent(out)::labels(:)
    logical,intent(out)::enabled
    allocate(labels(self%n_outputs_));labels=0
    if(self%outlier_mode_=='legacy')then
      enabled=self%allow_outliers
      if(enabled)then
        labels=self%outlier_label
        if(allocated(self%outlier_labels))then
          call require(size(self%outlier_labels)==self%n_outputs_,'outlier label count differs from target count')
          labels=self%outlier_labels
        end if
      end if
    else
      enabled=allocated(self%outlier_label_)
      if(enabled)labels=self%outlier_label_
    end if
  end subroutine
  function radius_classifier_proba(self,x) result(prob)
    class(radius_neighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::prob(:,:)
    type(neighbor_probability),allocatable::all_prob(:)
    call require(.not.self%outputs_2d_,'joint radius probabilities require predict_proba_multioutput')
    all_prob=self%predict_proba_multioutput(x);prob=all_prob(1)%values
  end function
  function radius_classifier_proba_multioutput(self,x)result(prob)
    class(radius_neighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    type(neighbor_probability),allocatable::prob(:)
    real(dp),allocatable::flat(:,:)
    type(csr_matrix)::graph
    integer,allocatable::class_sizes(:),labels(:)
    logical,allocatable::empty(:)
    logical::enabled,classmode
    integer::j,first,last,c,i
    call require(allocated(self%y_matrix_),'radius classifier is not fitted')
    class_sizes=[(size(self%classes_multi_(j)%values),j=1,self%n_outputs_)]
    if(self%fit_method_/='brute')then
      graph=self%radius_neighbors_graph(x,mode='distance')
      flat=radius_reduce_graph(self%encoded_y_,graph,self%weights,class_sizes,empty)
    else if(self%fit_method_=='brute'.and.self%has_metric_params_.and.classmode_available(self%metric,self%p,self%weights,self%outputs_2d_,x=x,sparse_training=self%sparse_x_))then
      graph=classmode_radius(self%metric,self%p,self%metric_params,self%radius,self%x_,self%sparse_x_,x=x)
      flat=radius_reduce_graph(self%encoded_y_,graph,self%weights,class_sizes,empty)
    else if(self%has_metric_params_)then
      graph=self%radius_neighbors_graph(x,mode='distance')
      flat=radius_reduce_graph(self%encoded_y_,graph,self%weights,class_sizes,empty)
    else if(allocated(self%sparse_x_))then
      graph=sparse_radius_graph(self%sparse_x_,x,self%radius,radius_effective_metric(self%metric_,self%p_), &
        .false.,self%p_)
      flat=radius_reduce_graph(self%encoded_y_,graph,self%weights,class_sizes,empty)
    else if(allocated(self%metric_object_).or.self%has_metric_params_.or.any(self%metric_==extended_supervised_metrics).or.self%metric=='nan_euclidean')then
      graph=self%radius_neighbors_graph(x,mode='distance')
      flat=radius_reduce_graph(self%encoded_y_,graph,self%weights,class_sizes,empty)
    else
    flat=regression_predict(self%x_,self%encoded_y_,self%metric_,self%p_,self%weights,0,self%radius,.true.,x, &
      class_sizes=class_sizes,empty_neighbors=empty)
    end if
    call radius_outlier_labels(self,labels,enabled)
    if(any(empty))call require(enabled,'query has no neighbors within radius and no outlier label')
    classmode=.false.
    if(present(x))classmode=radius_literal_outlier_mode(self,.true.)
    allocate(prob(self%n_outputs_));first=1
    do j=1,self%n_outputs_
      last=first+class_sizes(j)-1
      prob(j)%classes=self%classes_multi_(j)%values;prob(j)%values=flat(:,first:last)
      if(enabled)then
        c=label_index(prob(j)%classes,labels(j))
        if(c>0.and..not.classmode)then
          do i=1,size(empty)
            if(empty(i))prob(j)%values(i,c)=1
          end do
        end if
      end if
      first=last+1
    end do
  end function
  function radius_classifier_predict(self,x) result(y)
    class(radius_neighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::y(:),matrix(:,:)
    call require(.not.self%outputs_2d_,'joint radius labels require predict_matrix')
    matrix=self%predict_matrix(x);y=matrix(:,1)
  end function
  function radius_classifier_predict_matrix(self,x)result(y)
    class(radius_neighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::y(:,:),labels(:)
    type(neighbor_probability),allocatable::prob(:)
    logical::enabled
    integer::i,j,c
    prob=self%predict_proba_multioutput(x);call radius_outlier_labels(self,labels,enabled)
    allocate(y(size(prob(1)%values,1),self%n_outputs_))
    do j=1,self%n_outputs_
      do i=1,size(y,1)
        c=findloc(ieee_is_nan(prob(j)%values(i,:)),.true.,dim=1)
        if(c>0)then
          y(i,j)=prob(j)%classes(c)
        else if(all(prob(j)%values(i,:)==0))then
          call require(enabled,'zero class probabilities require an outlier label')
          y(i,j)=labels(j)
        else
          y(i,j)=prob(j)%classes(maxloc(prob(j)%values(i,:),dim=1))
        end if
      end do
    end do
  end function
  real(dp)function radius_classifier_score(self,x,y,sample_weight)result(v)
    class(radius_neighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    integer,intent(in)::y(:)
    v=accuracy_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  real(dp)function radius_classifier_score_matrix(self,x,y,sample_weight)result(v)
    class(radius_neighbors_classifier),intent(in)::self
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    integer,intent(in)::y(:,:)
    v=accuracy_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  subroutine radius_regressor_fit(self,x,y)
    class(radius_neighbors_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    call radius_regressor_fit_common(self,x,reshape(y,[size(y),1]),.false.)
  end subroutine
  subroutine radius_regressor_fit_matrix(self,x,y)
    class(radius_neighbors_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    call radius_regressor_fit_common(self,x,y,.true.)
  end subroutine
  subroutine radius_regressor_fit_common(self,x,y,matrix_target)
    class(radius_neighbors_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    logical,intent(in)::matrix_target
    call check_neighbor_x(x,constructor_metric(self%metric,self%metric_object),size(y,1));call check_x(y)
    call regression_parameters(x,self%metric,self%p,self%weights,self%metric_object,self%algorithm)
    call require(.not.ieee_is_nan(self%radius),'radius is NaN')
    call require(self%radius>=0,'radius must be nonnegative')
    call self%query_%fit(x,self%metric,self%p,self%algorithm,self%leaf_size,1, &
      metric_object=self%metric_object,metric_params=self%metric_params,radius_only=.true.)
    self%fit_method_=self%query_%fit_method()
    if(allocated(self%sparse_x_))deallocate(self%sparse_x_)
    call copy_metric_object(self%metric_object_,self%metric_object)
    self%metric_params_=self%metric_params
    self%has_metric_params_=self%metric_params%configured().or.any(self%metric==[character(16)::'seuclidean','mahalanobis'])
    if(allocated(self%metric_object))then
      self%metric_params_=neighbor_metric_parameters();self%has_metric_params_=.false.
    end if
    self%x_=x;self%y_matrix_=y;self%matrix_target_=matrix_target
    self%metric_=constructor_metric(self%metric,self%metric_object);self%p_=self%query_%effective_power()
    self%n_features_in_=size(x,2);self%n_outputs_=size(y,2);self%n_samples_fit_=size(x,1)
    if(allocated(self%y_))deallocate(self%y_)
    if(.not.matrix_target)self%y_=y(:,1)
  end subroutine
  function radius_regressor_predict_matrix(self,x)result(y)
    class(radius_neighbors_regressor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::y(:,:)
    type(csr_matrix)::graph
    call require(allocated(self%y_matrix_),'radius regressor is not fitted')
    if(self%fit_method_/='brute')then
      graph=self%radius_neighbors_graph(x,mode='distance')
      y=radius_reduce_graph(self%y_matrix_,graph,self%weights)
    else if(self%has_metric_params_)then
      graph=self%radius_neighbors_graph(x,mode='distance')
      y=radius_reduce_graph(self%y_matrix_,graph,self%weights)
    else if(allocated(self%sparse_x_))then
      graph=sparse_radius_graph(self%sparse_x_,x,self%radius,radius_effective_metric(self%metric_,self%p_), &
        .false.,self%p_)
      y=radius_reduce_graph(self%y_matrix_,graph,self%weights)
    else if(allocated(self%metric_object_).or.self%has_metric_params_.or.any(self%metric_==extended_supervised_metrics).or.self%metric=='nan_euclidean')then
      graph=self%radius_neighbors_graph(x,mode='distance')
      y=radius_reduce_graph(self%y_matrix_,graph,self%weights)
    else
    y=regression_predict(self%x_,self%y_matrix_,self%metric_,self%p_,self%weights,0,self%radius,.true.,x)
    end if
  end function
  function radius_regressor_predict(self,x)result(y)
    class(radius_neighbors_regressor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable::y(:),matrix(:,:)
    call require(.not.self%matrix_target_,'matrix-target neighbor regression requires predict_matrix')
    matrix=self%predict_matrix(x);y=matrix(:,1)
  end function
  real(dp)function radius_regressor_score(self,x,y,sample_weight)result(v)
    class(radius_neighbors_regressor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    real(dp),intent(in)::y(:)
    v=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  real(dp)function radius_regressor_score_matrix(self,x,y,sample_weight)result(v)
    class(radius_neighbors_regressor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    real(dp),intent(in)::y(:,:)
    v=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  ! NearestCentroid 1.6.1: sklearn/neighbors/_nearest_centroid.py.
  ! BSD attribution retained in THIRD_PARTY_NOTICES.md.
  elemental real(dp) function centroid_ratio(numerator,denominator) result(ratio)
    real(dp), intent(in) :: numerator,denominator
    if(ieee_is_nan(denominator)) then
      ratio=ieee_value(0._dp,ieee_quiet_nan)
    else if(denominator==0) then
      if(numerator==0) then
        ratio=ieee_value(0._dp,ieee_quiet_nan)
      else
        ratio=sign(ieee_value(0._dp,ieee_positive_inf),numerator)
      end if
    else if(denominator<1.and.abs(numerator)/huge(1._dp)>denominator) then
      ratio=sign(ieee_value(0._dp,ieee_positive_inf),numerator)
    else
      ratio=numerator/denominator
    end if
  end function
  subroutine centroid_fit(self,x,y)
    class(nearest_centroid), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp) :: mean(size(x,2)),s(size(x,2)),m,total,denominator,limit
    real(dp), allocatable :: values(:)
    integer, allocatable :: order(:),ids(:)
    integer :: c,k,n,j,nc,i,p
    call check_xy(x,size(y)); self%classes_=unique_labels(y); k=size(self%classes_); n=size(y); p=size(x,2)
    call require(k>1,'nearest centroid requires multiple classes')
    call require(self%metric=='euclidean'.or.self%metric=='manhattan','unknown centroid metric')
    call require(ieee_is_finite(self%shrink_threshold),'centroid shrink_threshold must be finite')
    call require(self%shrink_threshold>=0,'centroid shrink_threshold must be nonnegative')
    call require(self%prior_mode=='uniform'.or.self%prior_mode=='empirical','unknown centroid prior_mode')
    limit=sqrt(huge(1._dp))/(16*sqrt(real(n,dp)*real(p,dp)))
    call require(maxval(abs(x))<=limit,'centroid data exceeds working range')
    call require(any(maxval(x,dim=1)>minval(x,dim=1)),'nearest centroid all features have zero variance')
    self%n_features_in_=p
    if(allocated(self%priors)) then
      call require(size(self%priors)==k,'centroid priors must match class count')
      call require(all(ieee_is_finite(self%priors)),'centroid priors must be finite')
      call require(all(self%priors>=0),'centroid priors must be nonnegative')
      call require(maxval(self%priors)<=huge(1._dp)/k,'centroid prior total exceeds numeric range')
      self%class_prior_=self%priors; total=sum(self%class_prior_)
      if(abs(total-1)>1.e-8_dp+1.e-5_dp) then
        if(total==0) then
          self%class_prior_=ieee_value(0._dp,ieee_quiet_nan)
        else
          self%class_prior_=self%class_prior_/total
        end if
      end if
    else if(self%prior_mode=='empirical') then
      self%class_prior_=real([(count(y==self%classes_(c)),c=1,k)],dp)/n
    else
      self%class_prior_=spread(1._dp/k,1,k)
    end if
    if(allocated(self%centroids_)) deallocate(self%centroids_,self%deviations_)
    allocate(self%centroids_(k,p),self%deviations_(k,p))
    self%within_class_std_dev_=spread(0._dp,1,p); mean=sum(x,dim=1)/n
    do c=1,k
      ids=pack([(i,i=1,n)],y==self%classes_(c)); nc=size(ids)
      do j=1,p
        values=x(ids,j)
        if(self%metric=='manhattan') then
          order=argsort(values)
          self%centroids_(c,j)=(values(order((nc+1)/2))+values(order(nc/2+1)))/2
        else
          self%centroids_(c,j)=sum(values)/nc
        end if
        self%within_class_std_dev_(j)=self%within_class_std_dev_(j)+sum((values-self%centroids_(c,j))**2)
      end do
    end do
    if(n==k) then
      self%within_class_std_dev_=ieee_value(0._dp,ieee_quiet_nan)
    else
      self%within_class_std_dev_=sqrt(self%within_class_std_dev_/(n-k))
    end if
    s=self%within_class_std_dev_
    if(.not.any(ieee_is_nan(s))) then
      order=argsort(s); j=p
      s=s+(s(order((j+1)/2))+s(order(j/2+1)))/2
    end if
    do c=1,k
      m=sqrt(1._dp/count(y==self%classes_(c))-1._dp/n)
      do j=1,p
        denominator=m*s(j)
        self%deviations_(c,j)=centroid_ratio(self%centroids_(c,j)-mean(j),denominator)
        if(self%shrink_threshold==0) cycle
        if(ieee_is_nan(self%deviations_(c,j))) then
          self%centroids_(c,j)=ieee_value(0._dp,ieee_quiet_nan)
        else
          self%deviations_(c,j)=sign(max(abs(self%deviations_(c,j))-self%shrink_threshold,0._dp), &
            self%deviations_(c,j))
          if(.not.ieee_is_finite(self%deviations_(c,j)).and.denominator==0) then
            self%centroids_(c,j)=ieee_value(0._dp,ieee_quiet_nan)
          else
            self%centroids_(c,j)=mean(j)+denominator*self%deviations_(c,j)
          end if
        end if
      end do
    end do
  end subroutine
  subroutine centroid_query_check(self,x)
    class(nearest_centroid), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    call require(allocated(self%centroids_),'nearest centroid is not fitted')
    call check_x(x)
    call require(size(x,2)==self%n_features_in_,'centroid query feature count mismatch')
    call require(all(ieee_is_finite(self%centroids_)),'centroid query requires finite fitted centroids')
    call require(maxval(abs(x))<=sqrt(huge(1._dp))/(16*real(size(x,2),dp)), &
      'centroid query exceeds working range')
  end subroutine
  function centroid_discriminants(self,x) result(scores)
    class(nearest_centroid), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: scores(:,:),normalized(:,:),centers(:,:)
    real(dp) :: limit,scale
    integer :: j,c
    call centroid_query_check(self,x)
    call require(all(ieee_is_finite(self%within_class_std_dev_)), &
      'centroid discriminants require finite within-class deviations')
    normalized=x; centers=self%centroids_
    limit=sqrt(huge(1._dp))/(16*real(size(x,2),dp))
    do j=1,size(x,2)
      scale=self%within_class_std_dev_(j)
      if(scale==0) cycle
      if(scale<1) then
        call require(maxval(abs(normalized(:,j)))<=limit*scale.and.maxval(abs(centers(:,j)))<=limit*scale, &
          'centroid standardized values exceed working range')
      end if
      normalized(:,j)=normalized(:,j)/scale;centers(:,j)=centers(:,j)/scale
    end do
    call require(maxval(abs(normalized))<=limit.and.maxval(abs(centers))<=limit, &
      'centroid standardized values exceed working range')
    scores=-pairwise_distances(normalized,centers,self%metric)**2
    do c=1,size(self%classes_)
      if(ieee_is_nan(self%class_prior_(c))) then
        scores(:,c)=ieee_value(0._dp,ieee_quiet_nan)
      else if(self%class_prior_(c)==0) then
        scores(:,c)=ieee_value(0._dp,ieee_negative_inf)
      else
        scores(:,c)=scores(:,c)+2*log(self%class_prior_(c))
      end if
    end do
  end function
  function centroid_decision(self,x) result(scores)
    class(nearest_centroid), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: scores(:,:),raw(:,:)
    call require(self%metric=='euclidean','centroid decision/probability methods require euclidean metric')
    raw=centroid_discriminants(self,x)
    if(size(self%classes_)==2) then
      scores=reshape(raw(:,2)-raw(:,1),[size(x,1),1])
    else
      call move_alloc(raw,scores)
    end if
  end function
  function centroid_log_proba(self,x) result(scores)
    class(nearest_centroid), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: scores(:,:)
    integer :: i
    call require(self%metric=='euclidean','centroid decision/probability methods require euclidean metric')
    scores=centroid_discriminants(self,x)
    do i=1,size(x,1)
      if(any(ieee_is_nan(scores(i,:)))) then
        scores(i,:)=ieee_value(0._dp,ieee_quiet_nan)
      else
        scores(i,:)=scores(i,:)-maxval(scores(i,:))
        scores(i,:)=scores(i,:)-log(sum(exp(scores(i,:))))
      end if
    end do
  end function
  function centroid_proba(self,x) result(scores)
    class(nearest_centroid), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: scores(:,:)
    scores=exp(self%predict_log_proba(x))
  end function
  function centroid_predict(self,x) result(y)
    class(nearest_centroid), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: y(size(x,1)),i,c,index
    real(dp), allocatable :: d(:,:)
    logical :: uniform
    call centroid_query_check(self,x)
    uniform=.false.
    if(all(ieee_is_finite(self%class_prior_))) &
      uniform=all(abs(self%class_prior_-1._dp/size(self%classes_))<=1.e-8_dp+1.e-5_dp/size(self%classes_))
    if(uniform) then
      d=pairwise_distances(x,self%centroids_,self%metric)
      y=self%classes_(minloc(d,dim=2))
    else
      d=centroid_discriminants(self,x)
      do i=1,size(y)
        index=0
        do c=1,size(self%classes_)
          if(ieee_is_nan(d(i,c))) then
            index=c;exit
          end if
        end do
        if(index==0) index=maxloc(d(i,:),dim=1)
        y(i)=self%classes_(index)
      end do
    end if
  end function
  real(dp) function centroid_score(self,x,y) result(v)
    class(nearest_centroid), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    v=accuracy_score(y,self%predict(x))
  end function
  subroutine check_sparse_named_params(self)
    class(nearest_neighbors),intent(in)::self
    if(self%metric_=='euclidean')return
    call require(.not.self%metric_params_%configured(),'unsupported sparse named metric parameters')
  end subroutine
  function sparse_metric(self)result(metric)
    class(nearest_neighbors),intent(in)::self
    character(16)::metric
    metric=self%metric_
    if(metric=='p')then
      metric='minkowski';return
    else if(metric=='infinity')then
      metric='chebyshev';return
    end if
    if(metric=='minkowski')then
      if(self%p_==1)metric='manhattan'
      if(self%p_==2)metric='euclidean'
      if(.not.ieee_is_finite(self%p_))metric='chebyshev'
    end if
  end function
  subroutine neighbors_fit_sparse(self,x)
    class(nearest_neighbors),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(neighbor_query_state)::empty
    character(16)::effective,resolved
    real(dp)::power
    call require(.not.ieee_is_nan(self%p),'neighbor p is NaN')
    call require(self%p>0,'neighbor p must be positive')
    self%has_metric_params_=self%metric_params%configured()
    if(allocated(self%metric_object))then
      self%metric_params_=neighbor_metric_parameters();self%has_metric_params_=.false.
      call object_sparse_controls(x,self%metric_object,self%p,self%algorithm,self%leaf_size,self%n_neighbors,self%radius)
      effective='__object__';call self%query_%fit_csr(x,self%metric_object)
    else
      call self%metric_params%resolve(self%metric,self%p,resolved,power,self%metric_params_)
      if(self%metric=='minkowski')call require(.not.allocated(self%metric_params%w),'unsupported sparse weighted Minkowski metric')
      call sparse_neighbor_controls(x,resolved,power,self%algorithm,self%leaf_size,self%n_neighbors,self%radius,effective)
      self%query_=empty
    end if
    if(allocated(self%x_))deallocate(self%x_)
    if(allocated(self%sparse_x_))deallocate(self%sparse_x_)
    allocate(self%sparse_x_,source=x)
    if(effective=='precomputed')self%sparse_x_=sort_graph_by_row_values(self%sparse_x_, &
      copy=.true.,warn_when_not_sorted=.false.)
    call copy_metric_object(self%metric_object_,self%metric_object)
    self%metric_=constructor_metric(self%metric,self%metric_object);self%p_=self%p
    if(.not.allocated(self%metric_object))then
      self%metric_=effective;self%p_=power
    end if
    self%n_features_in_=x%n_cols;self%n_samples_fit_=x%n_rows;self%fit_method_='brute'
  end subroutine
  subroutine neighbors_query_sparse(self,x,distances,indices,n_neighbors)
    class(nearest_neighbors),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    integer::k
    call require(allocated(self%x_).or.allocated(self%sparse_x_),'nearest_neighbors is not fitted')
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    if(allocated(self%sparse_x_))then
      if(allocated(self%metric_object_))then
        call self%query_%kneighbors_from_csr(self%sparse_x_,distances=distances,indices=indices,n_neighbors=k,x_csr=x,metric_state=self%metric_object_)
      else
        call check_sparse_named_params(self)
        call sparse_kneighbors(self%sparse_x_,x,distances,indices,k,sparse_metric(self),self%p_)
      end if
    else
      call require(self%fit_method_=='brute','tree neighbor queries require dense input')
      if(allocated(self%metric_object_).or.self%query_%uses_metric_parameters())then
        call self%query_%kneighbors_csr(self%x_,x,distances,indices,k,metric_state=self%metric_object_)
      else
        call sparse_kneighbors(self%x_,x,distances,indices,k,sparse_metric(self),self%p_)
      end if
    end if
  end subroutine
  function neighbors_csr_graph_sparse(self,x,mode,n_neighbors)result(graph)
    class(nearest_neighbors),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    type(csr_matrix)::graph
    real(dp),allocatable::d(:,:)
    integer,allocatable::ids(:,:)
    call self%kneighbors(x,d,ids,n_neighbors)
    graph=neighbor_knn_csr(d,ids,self%n_samples_fit_,mode)
  end function
  function neighbors_graph_sparse(self,x,mode,n_neighbors)result(graph)
    class(nearest_neighbors),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    real(dp),allocatable::graph(:,:)
    type(csr_matrix)::stored
    stored=self%kneighbors_graph_csr(x,mode,n_neighbors);graph=stored%to_dense()
  end function
  function neighbors_radius_graph_sparse(self,x,radius,mode,sort_results)result(graph)
    class(nearest_neighbors),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    real(dp),optional,intent(in)::radius
    character(*),optional,intent(in)::mode
    logical,optional,intent(in)::sort_results
    type(csr_matrix)::graph
    character(16)::kind
    real(dp)::r
    logical::sorted
    call require(allocated(self%x_).or.allocated(self%sparse_x_),'nearest_neighbors is not fitted')
    r=self%radius;if(present(radius))r=radius
    kind='connectivity';if(present(mode))kind=mode
    call require(kind=='connectivity'.or.kind=='distance','unknown graph mode')
    sorted=.false.;if(present(sort_results))sorted=sort_results.and.kind=='distance'
    if(allocated(self%sparse_x_))call require(.not.allocated(self%metric_object_), &
      'brute radius queries require a named metric')
    if(allocated(self%sparse_x_))then
      call check_sparse_named_params(self)
      graph=sparse_radius_graph(self%sparse_x_,x,r,sparse_metric(self),sorted,self%p_)
    else
      call require(self%fit_method_=='brute','tree neighbor queries require dense input')
      if(allocated(self%metric_object_).or.self%query_%uses_metric_parameters())then
        graph=self%query_%radius_graph_csr(self%x_,x,r,sorted)
      else
        graph=sparse_radius_graph(self%x_,x,r,sparse_metric(self),sorted,self%p_)
      end if
    end if
    if(kind=='connectivity')graph%data=1
  end function
  function radius_query_sparse(self,x,radius)result(mask)
    class(nearest_neighbors),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    real(dp),optional,intent(in)::radius
    logical,allocatable::mask(:,:)
    type(csr_matrix)::graph
    integer::row
    graph=self%radius_neighbors_graph(x,radius)
    allocate(mask(graph%n_rows,graph%n_cols));mask=.false.
    do row=1,graph%n_rows
      mask(row,graph%indices(graph%indptr(row):graph%indptr(row+1)-1))=.true.
    end do
  end function

  function knn_predict_dense(search,targets,weights,k,x,class_sizes,vote_mode,validation_metric)result(prediction)
    type(nearest_neighbors),intent(in)::search
    real(dp),intent(in)::targets(:,:)
    character(*),intent(in)::weights
    integer,intent(in)::k
    real(dp),optional,intent(in)::x(:,:)
    integer,optional,intent(in)::class_sizes(:)
    character(*),optional,intent(in)::validation_metric
    logical,optional,intent(in)::vote_mode
    real(dp),allocatable::prediction(:,:),distances(:,:)
    integer,allocatable::indices(:,:)
    if(present(validation_metric))then
      call dense_neighbor_query(search,x,distances,indices,k,validation_metric)
    else
      call search%kneighbors(x,distances,indices,k)
    end if
    prediction=knn_reduce(targets,distances,indices,weights,class_sizes,vote_mode)
  end function
  function knn_predict_csr(search,targets,weights,k,x,class_sizes,vote_mode)result(prediction)
    type(nearest_neighbors),intent(inout)::search
    real(dp),intent(in)::targets(:,:)
    character(*),intent(in)::weights
    integer,intent(in)::k
    type(csr_matrix),intent(in)::x
    integer,optional,intent(in)::class_sizes(:)
    logical,optional,intent(in)::vote_mode
    real(dp),allocatable::prediction(:,:),distances(:,:)
    integer,allocatable::indices(:,:)
    call search%kneighbors(x,distances,indices,k)
    prediction=knn_reduce(targets,distances,indices,weights,class_sizes,vote_mode)
  end function
  function knn_reduce(targets,distances,indices,weights,class_sizes,vote_mode)result(prediction)
    real(dp),intent(in)::targets(:,:),distances(:,:)
    integer,intent(in)::indices(:,:)
    character(*),intent(in)::weights
    integer,optional,intent(in)::class_sizes(:)
    logical,optional,intent(in)::vote_mode
    real(dp),allocatable::prediction(:,:)
    logical::mode,modes(size(ieee_all)),flags(size(ieee_all))
    integer::outputs,row
    integer::mapped(size(indices,2))
    call require(weights=='uniform'.or.weights=='distance','unknown neighbor weights')
    mode=.false.;if(present(vote_mode))mode=vote_mode
    outputs=size(targets,2)
    if(present(class_sizes))then
      if(.not.mode)outputs=sum(class_sizes)
    end if
    allocate(prediction(size(indices,1),outputs))
    call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
    call ieee_set_halting_mode(ieee_all,.false.)
    do row=1,size(indices,1)
      call require(all(indices(row,:)>=0).and.all(indices(row,:)<=size(targets,1)), &
        'neighbor target index is out of range')
      mapped=indices(row,:)
      ! Python's target[neighbor_indices] wraps its -1 heap sentinel to the
      ! last fitted target. Public one-based neighbor queries retain zero.
      where(mapped==0)mapped=size(targets,1)
      if(present(class_sizes))then
        prediction(row,:)=classification_reduce(targets(mapped,:),distances(row,:),weights,class_sizes,mode,.false.)
      else
        prediction(row,:)=regression_average(targets(mapped,:),distances(row,:),weights,.true.)
      end if
    end do
    call ieee_set_flag(ieee_all,flags);call ieee_set_halting_mode(ieee_all,modes)
  end function


  subroutine knc_fit_csr(self,x,y)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    call knc_fit_matrix_csr(self,x,reshape(y,[size(y),1]))
  end subroutine

  subroutine knc_fit_matrix_csr(self,x,y)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    integer::i,j
    call x%validate();call require(x%n_rows==size(y,1),'neighbor X and y sample counts differ');call require(size(y,2)>0,'neighbor classification needs target columns')
    call require(self%weights=='uniform'.or.self%weights=='distance','unknown neighbor weights')
    self%search_%n_neighbors=self%n_neighbors; self%search_%metric=self%metric; self%search_%p=self%p
    self%search_%algorithm=self%algorithm;self%search_%leaf_size=self%leaf_size
    call copy_metric_object(self%search_%metric_object,self%metric_object)
    self%search_%metric_params=self%metric_params
    call self%search_%fit(x)
    self%y_matrix_=y;self%outputs_2d_=size(y,2)>1
    self%n_features_in_=x%n_cols;self%n_outputs_=size(y,2);self%n_samples_fit_=x%n_rows
    if(allocated(self%classes_multi_))deallocate(self%classes_multi_)
    allocate(self%classes_multi_(size(y,2)))
    self%encoded_y_=real(y,dp)
    do j=1,size(y,2)
      self%classes_multi_(j)%values=unique_labels(y(:,j))
      do i=1,size(y,1)
        self%encoded_y_(i,j)=real(label_index(self%classes_multi_(j)%values,y(i,j)),dp)
      end do
    end do
    if(allocated(self%y_))deallocate(self%y_)
    if(allocated(self%classes_))deallocate(self%classes_)
    if(.not.self%outputs_2d_)then
      self%y_=y(:,1);self%classes_=self%classes_multi_(1)%values
    end if
  end subroutine

  function knc_proba_csr(self,x) result(prob)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::prob(:,:)
    type(neighbor_probability),allocatable::all_prob(:)
    call require(.not.self%outputs_2d_,'joint neighbor probabilities require predict_proba_multioutput')
    all_prob=self%predict_proba_multioutput(x);prob=all_prob(1)%values
  end function

  function knc_proba_multioutput_csr(self,x)result(prob)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(neighbor_probability),allocatable::prob(:)
    real(dp),allocatable::flat(:,:)
    integer,allocatable::class_sizes(:)
    integer::j,first,last
    call require(.not.(self%search_%fit_method_=='brute'.and.allocated(self%search_%metric_object_).and.self%weights=='uniform'.and..not.self%outputs_2d_), &
      'scalar uniform class mode requires a named metric')
    call require(allocated(self%y_matrix_),'kneighbors_classifier is not fitted')
    class_sizes=[(size(self%classes_multi_(j)%values),j=1,self%n_outputs_)]
    if(self%search_%fit_method_=='brute'.and.self%search_%has_metric_params_.and.classmode_available(self%metric,self%p,self%weights,self%outputs_2d_,x_csr=x,sparse_training=self%search_%sparse_x_))then
      flat=classmode_knn(self%search_,self%encoded_y_,self%n_neighbors,self%metric,self%p,self%metric_params,class_sizes,x_csr=x)
    else
    flat=knn_predict_csr(self%search_,self%encoded_y_,self%weights,self%n_neighbors,x,class_sizes)
    end if
    allocate(prob(self%n_outputs_));first=1
    do j=1,self%n_outputs_
      last=first+class_sizes(j)-1
      prob(j)%classes=self%classes_multi_(j)%values;prob(j)%values=flat(:,first:last);first=last+1
    end do
  end function

  function knc_predict_csr(self,x) result(y)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::y(:),matrix(:,:)
    call require(.not.self%outputs_2d_,'joint neighbor labels require predict_matrix')
    matrix=self%predict_matrix(x);y=matrix(:,1)
  end function

  function knc_predict_matrix_csr(self,x)result(y)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::y(:,:),class_sizes(:)
    real(dp),allocatable::codes(:,:)
    integer::j
    call require(.not.(self%search_%fit_method_=='brute'.and.allocated(self%search_%metric_object_).and.self%weights=='uniform'.and..not.self%outputs_2d_), &
      'scalar uniform class mode requires a named metric')
    call require(allocated(self%y_matrix_),'kneighbors_classifier is not fitted')
    class_sizes=[(size(self%classes_multi_(j)%values),j=1,self%n_outputs_)]
    if(self%search_%fit_method_=='brute'.and.self%search_%has_metric_params_.and.classmode_available(self%metric,self%p,self%weights,self%outputs_2d_,x_csr=x,sparse_training=self%search_%sparse_x_))then
      codes=classmode_knn(self%search_,self%encoded_y_,self%n_neighbors,self%metric,self%p,self%metric_params,class_sizes,vote_mode=.true.,x_csr=x)
    else
    codes=knn_predict_csr(self%search_,self%encoded_y_,self%weights,self%n_neighbors,x,class_sizes,.true.)
    end if
    allocate(y(size(codes,1),self%n_outputs_))
    do j=1,self%n_outputs_
      y(:,j)=self%classes_multi_(j)%values(int(codes(:,j)))
    end do
  end function

  real(dp)function knc_score_csr(self,x,y,sample_weight)result(v)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    integer,intent(in)::y(:)
    v=accuracy_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function

  real(dp)function knc_score_matrix_csr(self,x,y,sample_weight)result(v)
    class(kneighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    integer,intent(in)::y(:,:)
    v=accuracy_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function

  subroutine knr_fit_csr(self,x,y)
    class(kneighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    call knr_fit_common_csr(self,x,reshape(y,[size(y),1]),.false.)
  end subroutine

  subroutine knr_fit_matrix_csr(self,x,y)
    class(kneighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    call knr_fit_common_csr(self,x,y,.true.)
  end subroutine

  subroutine knr_fit_common_csr(self,x,y,matrix_target)
    class(kneighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::matrix_target
    call x%validate();call require(x%n_rows==size(y,1),'neighbor X and y sample counts differ');call check_x(y)
    call require(self%weights=='uniform'.or.self%weights=='distance','unknown neighbor weights')
    self%search_%n_neighbors=self%n_neighbors;self%search_%metric=self%metric;self%search_%p=self%p
    self%search_%algorithm=self%algorithm;self%search_%leaf_size=self%leaf_size
    call copy_metric_object(self%search_%metric_object,self%metric_object)
    self%search_%metric_params=self%metric_params
    call self%search_%fit(x)
    self%y_matrix_=y;self%matrix_target_=matrix_target
    self%n_outputs_=size(y,2);self%n_features_in_=x%n_cols;self%n_samples_fit_=x%n_rows
    if(allocated(self%y_))deallocate(self%y_)
    if(.not.matrix_target)self%y_=y(:,1)
  end subroutine

  function knr_predict_csr(self,x)result(y)
    class(kneighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::y(:),matrix(:,:)
    call require(.not.self%matrix_target_,'matrix-target neighbor regression requires predict_matrix')
    matrix=self%predict_matrix(x);y=matrix(:,1)
  end function

  function knr_predict_matrix_csr(self,x)result(y)
    class(kneighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    call require(allocated(self%y_matrix_),'kneighbors_regressor is not fitted')
    y=knn_predict_csr(self%search_,self%y_matrix_,self%weights,self%n_neighbors,x)
  end function

  real(dp)function knr_score_csr(self,x,y,sample_weight)result(v)
    class(kneighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),intent(in)::y(:)
    v=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function

  real(dp)function knr_score_matrix_csr(self,x,y,sample_weight)result(v)
    class(kneighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),intent(in)::y(:,:)
    v=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  logical function radius_literal_outlier_mode(self,query_nonempty)result(active)
    class(radius_neighbors_classifier),intent(in)::self
    logical,intent(in)::query_nonempty
    character(16)::kind
    ! Source's scalar uniform ClassMode backend receives the literal
    ! "most_frequent" parameter, rather than the fitted numeric outlier label.
    ! Its empty-neighborhood probability row therefore remains all zero.
    kind=radius_effective_metric(self%metric_,self%p_)
    if(self%has_metric_params_)then
      kind=self%metric
      if(kind=='minkowski'.and..not.ieee_is_nan(self%p))then
        if(self%p==2)kind='euclidean'
      end if
    end if
    active=self%fit_method_=='brute'.and.query_nonempty.and.self%weights=='uniform'.and..not.self%outputs_2d_.and. &
      self%outlier_mode_=='most_frequent'.and.any(kind==[character(16):: &
      'manhattan','cityblock','l1','minkowski','chebyshev','l2','haversine','braycurtis','canberra','seuclidean'])
    if(allocated(self%sparse_x_))active=active.and.size(self%sparse_x_%data)>0
  end function
  function radius_effective_metric(metric,p)result(kind)
    character(*),intent(in)::metric
    real(dp),intent(in)::p
    character(16)::kind
    kind=metric
    if(metric=='minkowski')then
      if(p==1)kind='manhattan'
      if(p==2)kind='euclidean'
      if(.not.ieee_is_finite(p))kind='chebyshev'
    end if
  end function
  function radius_fitted_sparse_graph(training,radius,mode,metric,p,include_self)result(graph)
    type(csr_matrix),intent(in)::training
    real(dp),intent(in)::radius,p
    character(*),optional,intent(in)::mode
    character(*),intent(in)::metric
    logical,intent(in)::include_self
    type(csr_matrix)::graph
    character(16)::kind,effective
    kind='connectivity';if(present(mode))kind=mode
    call require(kind=='connectivity'.or.kind=='distance','invalid functional graph mode')
    effective=radius_effective_metric(metric,p)
    graph=sparse_radius_graph(training,radius=radius,metric=effective,sort_results=.false.,power=p, &
      include_self=include_self)
    if(kind=='connectivity')graph%data=1
  end function
  function radius_reduce_graph(targets,graph,weights,class_sizes,empty_neighbors)result(prediction)
    real(dp),intent(in)::targets(:,:)
    type(csr_matrix),intent(in)::graph
    character(*),intent(in)::weights
    integer,optional,intent(in)::class_sizes(:)
    logical,allocatable,optional,intent(out)::empty_neighbors(:)
    real(dp),allocatable::prediction(:,:)
    logical::modes(size(ieee_all)),flags(size(ieee_all)),empty
    integer::outputs,row,first,last
    call require(weights=='uniform'.or.weights=='distance','unknown neighbor weights')
    outputs=size(targets,2);if(present(class_sizes))outputs=sum(class_sizes)
    allocate(prediction(graph%n_rows,outputs))
    if(present(empty_neighbors))allocate(empty_neighbors(graph%n_rows))
    call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
    call ieee_set_halting_mode(ieee_all,.false.)
    do row=1,graph%n_rows
      first=graph%indptr(row);last=graph%indptr(row+1)-1;empty=last<first
      if(present(empty_neighbors))empty_neighbors(row)=empty
      if(empty)then
        if(present(class_sizes))then
          prediction(row,:)=0
        else
          prediction(row,:)=ieee_value(0._dp,ieee_quiet_nan)
        end if
      else if(present(class_sizes))then
        prediction(row,:)=classification_reduce(targets(graph%indices(first:last),:),graph%data(first:last), &
          weights,class_sizes,.false.,.true.)
      else
        prediction(row,:)=regression_average(targets(graph%indices(first:last),:),graph%data(first:last),weights,.false.)
      end if
    end do
    call ieee_set_flag(ieee_all,flags);call ieee_set_halting_mode(ieee_all,modes)
  end function

  subroutine radius_classifier_fit_csr(self,x,y)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    call radius_classifier_fit_matrix_csr(self,x,reshape(y,[size(y),1]))
  end subroutine

  subroutine radius_classifier_fit_matrix_csr(self,x,y)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    integer::i,j,c
    integer,allocatable::counts(:)
    logical::enabled
    character(16)::effective
    type(neighbor_query_state)::empty_query
    call copy_metric_object(self%metric_object_,self%metric_object)
    self%metric_params_=self%metric_params
    self%has_metric_params_=self%metric_params%configured().or.any(self%metric==[character(16)::'seuclidean','mahalanobis'])
    if(allocated(self%metric_object))then
      self%metric_params_=neighbor_metric_parameters();self%has_metric_params_=.false.
    end if
    call x%validate();call require(x%n_rows==size(y,1),'neighbor X and y sample counts differ');call require(size(y,2)>0,'radius classification needs target columns')
    call require(self%weights=='uniform'.or.self%weights=='distance','unknown neighbor weights')
    if(allocated(self%metric_object))then
      call object_sparse_controls(x,self%metric_object,self%p,self%algorithm,self%leaf_size,1,self%radius);effective='__object__'
    else
      call named_sparse_controls(x,self%metric,self%p,self%metric_params,self%algorithm,self%leaf_size,1,self%radius,effective)
    end if
    call require(.not.ieee_is_nan(self%radius),'radius is NaN')
    call require(self%radius>=0,'radius must be nonnegative')
    call require(any(self%outlier_mode==[character(20)::'legacy','error','label','most_frequent']), &
      'unknown radius outlier mode')
    self%query_=empty_query
    self%fit_method_='brute'
    if(allocated(self%x_))deallocate(self%x_)
    self%sparse_x_=x;self%y_matrix_=y;self%metric_=constructor_metric(self%metric,self%metric_object);self%p_=self%p
    self%outputs_2d_=size(y,2)>1;self%n_outputs_=size(y,2)
    self%n_features_in_=x%n_cols;self%n_samples_fit_=x%n_rows
    self%outlier_mode_=self%outlier_mode
    if(allocated(self%classes_multi_))deallocate(self%classes_multi_)
    allocate(self%classes_multi_(self%n_outputs_));self%encoded_y_=real(y,dp)
    do j=1,self%n_outputs_
      self%classes_multi_(j)%values=unique_labels(y(:,j))
      do i=1,size(y,1)
        self%encoded_y_(i,j)=real(label_index(self%classes_multi_(j)%values,y(i,j)),dp)
      end do
    end do
    if(allocated(self%classes_))deallocate(self%classes_)
    if(allocated(self%y_))deallocate(self%y_)
    if(.not.self%outputs_2d_)then
      self%classes_=self%classes_multi_(1)%values;self%y_=y(:,1)
    end if
    if(allocated(self%outlier_label_))deallocate(self%outlier_label_)
    enabled=self%outlier_mode_=='label'.or.self%outlier_mode_=='most_frequent'
    if(self%outlier_mode_=='legacy')enabled=self%allow_outliers
    if(enabled)then
      allocate(self%outlier_label_(self%n_outputs_));self%outlier_label_=self%outlier_label
      if(self%outlier_mode_=='most_frequent')then
        do j=1,self%n_outputs_
          counts=[(count(y(:,j)==self%classes_multi_(j)%values(c)),c=1,size(self%classes_multi_(j)%values))]
          self%outlier_label_(j)=self%classes_multi_(j)%values(maxloc(counts,dim=1))
        end do
      else if(allocated(self%outlier_labels))then
        call require(size(self%outlier_labels)==self%n_outputs_,'outlier label count differs from target count')
        self%outlier_label_=self%outlier_labels
      end if
    end if
  end subroutine

  subroutine radius_regressor_fit_csr(self,x,y)
    class(radius_neighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    call radius_regressor_fit_common_csr(self,x,reshape(y,[size(y),1]),.false.)
  end subroutine

  subroutine radius_regressor_fit_matrix_csr(self,x,y)
    class(radius_neighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    call radius_regressor_fit_common_csr(self,x,y,.true.)
  end subroutine

  subroutine radius_regressor_fit_common_csr(self,x,y,matrix_target)
    class(radius_neighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    logical,intent(in)::matrix_target
    character(16)::effective
    type(neighbor_query_state)::empty_query
    call copy_metric_object(self%metric_object_,self%metric_object)
    self%metric_params_=self%metric_params
    self%has_metric_params_=self%metric_params%configured().or.any(self%metric==[character(16)::'seuclidean','mahalanobis'])
    if(allocated(self%metric_object))then
      self%metric_params_=neighbor_metric_parameters();self%has_metric_params_=.false.
    end if
    call x%validate();call require(x%n_rows==size(y,1),'neighbor X and y sample counts differ');call check_x(y)
    call require(self%weights=='uniform'.or.self%weights=='distance','unknown neighbor weights')
    if(allocated(self%metric_object))then
      call object_sparse_controls(x,self%metric_object,self%p,self%algorithm,self%leaf_size,1,self%radius);effective='__object__'
    else
      call named_sparse_controls(x,self%metric,self%p,self%metric_params,self%algorithm,self%leaf_size,1,self%radius,effective)
    end if
    call require(.not.ieee_is_nan(self%radius),'radius is NaN')
    call require(self%radius>=0,'radius must be nonnegative')
    self%query_=empty_query
    self%fit_method_='brute'
    if(allocated(self%x_))deallocate(self%x_)
    self%sparse_x_=x;self%y_matrix_=y;self%matrix_target_=matrix_target
    self%metric_=constructor_metric(self%metric,self%metric_object);self%p_=self%p
    self%n_features_in_=x%n_cols;self%n_outputs_=size(y,2);self%n_samples_fit_=x%n_rows
    if(allocated(self%y_))deallocate(self%y_)
    if(.not.matrix_target)self%y_=y(:,1)
  end subroutine

  function radius_classifier_proba_multioutput_csr(self,x)result(prob)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(neighbor_probability),allocatable::prob(:)
    real(dp),allocatable::flat(:,:)
    type(csr_matrix)::graph
    integer,allocatable::class_sizes(:),labels(:)
    logical,allocatable::empty(:)
    logical::enabled,classmode
    integer::j,first,last,c,i
    call require(.not.allocated(self%metric_object_),'brute radius queries require a named metric')
    call require(allocated(self%y_matrix_),'radius classifier is not fitted')
    class_sizes=[(size(self%classes_multi_(j)%values),j=1,self%n_outputs_)]
    if(self%fit_method_/='brute')then
      graph=self%radius_neighbors_graph(x,mode='distance')
      flat=radius_reduce_graph(self%encoded_y_,graph,self%weights,class_sizes,empty)
    else if(self%fit_method_=='brute'.and.self%has_metric_params_.and.classmode_available(self%metric,self%p,self%weights,self%outputs_2d_,x_csr=x,sparse_training=self%sparse_x_))then
      graph=classmode_radius(self%metric,self%p,self%metric_params,self%radius,self%x_,self%sparse_x_,x_csr=x)
      flat=radius_reduce_graph(self%encoded_y_,graph,self%weights,class_sizes,empty)
    else if(self%has_metric_params_)then
      graph=self%radius_neighbors_graph(x,mode='distance')
      flat=radius_reduce_graph(self%encoded_y_,graph,self%weights,class_sizes,empty)
    else if(allocated(self%sparse_x_))then
      graph=sparse_radius_graph(self%sparse_x_,x,self%radius,radius_effective_metric(self%metric_,self%p_), &
        .false.,self%p_)
      flat=radius_reduce_graph(self%encoded_y_,graph,self%weights,class_sizes,empty)
    else
      graph=sparse_radius_graph(self%x_,x,self%radius,radius_effective_metric(self%metric_,self%p_), &
        .false.,self%p_)
      flat=radius_reduce_graph(self%encoded_y_,graph,self%weights,class_sizes,empty)
    end if
    call radius_outlier_labels(self,labels,enabled)
    if(any(empty))call require(enabled,'query has no neighbors within radius and no outlier label')
    classmode=radius_literal_outlier_mode(self,size(x%data)>0)
    allocate(prob(self%n_outputs_));first=1
    do j=1,self%n_outputs_
      last=first+class_sizes(j)-1
      prob(j)%classes=self%classes_multi_(j)%values;prob(j)%values=flat(:,first:last)
      if(enabled)then
        c=label_index(prob(j)%classes,labels(j))
        if(c>0.and..not.classmode)then
          do i=1,size(empty)
            if(empty(i))prob(j)%values(i,c)=1
          end do
        end if
      end if
      first=last+1
    end do
  end function

  function radius_classifier_predict_csr(self,x) result(y)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::y(:),matrix(:,:)
    call require(.not.self%outputs_2d_,'joint radius labels require predict_matrix')
    matrix=self%predict_matrix(x);y=matrix(:,1)
  end function

  real(dp)function radius_classifier_score_csr(self,x,y,sample_weight)result(v)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    integer,intent(in)::y(:)
    v=accuracy_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function

  real(dp)function radius_classifier_score_matrix_csr(self,x,y,sample_weight)result(v)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    integer,intent(in)::y(:,:)
    v=accuracy_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function

  function radius_classifier_proba_csr(self,x) result(prob)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::prob(:,:)
    type(neighbor_probability),allocatable::all_prob(:)
    call require(.not.self%outputs_2d_,'joint radius probabilities require predict_proba_multioutput')
    all_prob=self%predict_proba_multioutput(x);prob=all_prob(1)%values
  end function

  function radius_classifier_predict_matrix_csr(self,x)result(y)
    class(radius_neighbors_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::y(:,:),labels(:)
    type(neighbor_probability),allocatable::prob(:)
    logical::enabled
    integer::i,j,c
    prob=self%predict_proba_multioutput(x);call radius_outlier_labels(self,labels,enabled)
    allocate(y(size(prob(1)%values,1),self%n_outputs_))
    do j=1,self%n_outputs_
      do i=1,size(y,1)
        c=findloc(ieee_is_nan(prob(j)%values(i,:)),.true.,dim=1)
        if(c>0)then
          y(i,j)=prob(j)%classes(c)
        else if(all(prob(j)%values(i,:)==0))then
          call require(enabled,'zero class probabilities require an outlier label')
          y(i,j)=labels(j)
        else
          y(i,j)=prob(j)%classes(maxloc(prob(j)%values(i,:),dim=1))
        end if
      end do
    end do
  end function

  function radius_regressor_predict_matrix_csr(self,x)result(y)
    class(radius_neighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    type(csr_matrix)::graph
    call require(self%fit_method_/='brute'.or..not.allocated(self%metric_object_),'brute radius queries require a named metric')
    call require(allocated(self%y_matrix_),'radius regressor is not fitted')
    if(self%fit_method_/='brute')then
      graph=self%radius_neighbors_graph(x,mode='distance')
      y=radius_reduce_graph(self%y_matrix_,graph,self%weights)
    else if(self%has_metric_params_)then
      graph=self%radius_neighbors_graph(x,mode='distance')
      y=radius_reduce_graph(self%y_matrix_,graph,self%weights)
    else if(allocated(self%sparse_x_))then
      graph=sparse_radius_graph(self%sparse_x_,x,self%radius,radius_effective_metric(self%metric_,self%p_), &
        .false.,self%p_)
      y=radius_reduce_graph(self%y_matrix_,graph,self%weights)
    else
      graph=sparse_radius_graph(self%x_,x,self%radius,radius_effective_metric(self%metric_,self%p_), &
        .false.,self%p_)
      y=radius_reduce_graph(self%y_matrix_,graph,self%weights)
    end if
  end function

  function radius_regressor_predict_csr(self,x)result(y)
    class(radius_neighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::y(:),matrix(:,:)
    call require(.not.self%matrix_target_,'matrix-target neighbor regression requires predict_matrix')
    matrix=self%predict_matrix(x);y=matrix(:,1)
  end function

  real(dp)function radius_regressor_score_csr(self,x,y,sample_weight)result(v)
    class(radius_neighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),intent(in)::y(:)
    v=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function

  real(dp)function radius_regressor_score_matrix_csr(self,x,y,sample_weight)result(v)
    class(radius_neighbors_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),intent(in)::y(:,:)
    v=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  ! Supervised fitted query adapters follow sklearn 1.6.1 neighbors/_base.py.
  ! Existing query engines retain their BSD notices; owned adapters are MIT.
  subroutine knc_query_dense(self,x,distances,indices,n_neighbors)
    class(kneighbors_classifier),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    integer::k
    if(.not.present(x).and.allocated(self%search_%sparse_x_))then
      call require(self%search_%metric_/='precomputed'.or.self%metric=='precomputed', &
        'sparse precomputed neighbor queries require the fitted constructor metric')
    end if
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    call dense_neighbor_query(self%search_,x,distances,indices,k,constructor_metric(self%metric,self%metric_object))
  end subroutine
  function knc_csr_graph_dense(self,x,mode,n_neighbors)result(graph)
    class(kneighbors_classifier),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    type(csr_matrix)::graph
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call self%kneighbors(x,distances,indices,n_neighbors)
    graph=neighbor_knn_csr(distances,indices,self%n_samples_fit_,mode)
  end function
  function knc_graph_dense(self,x,mode,n_neighbors)result(graph)
    class(kneighbors_classifier),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    real(dp),allocatable::graph(:,:)
    type(csr_matrix)::stored
    stored=self%kneighbors_graph_csr(x,mode,n_neighbors);graph=stored%to_dense()
  end function
  subroutine knc_query_csr(self,x,distances,indices,n_neighbors)
    class(kneighbors_classifier),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    integer::k
    call require(self%search_%metric_/='precomputed'.or.self%metric=='precomputed', &
      'sparse precomputed neighbor queries require the fitted constructor metric')
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    call self%search_%kneighbors(x,distances,indices,k)
  end subroutine
  function knc_csr_graph_csr(self,x,mode,n_neighbors)result(graph)
    class(kneighbors_classifier),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    type(csr_matrix)::graph
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call self%kneighbors(x,distances,indices,n_neighbors)
    graph=neighbor_knn_csr(distances,indices,self%n_samples_fit_,mode)
  end function
  function knc_graph_csr_query(self,x,mode,n_neighbors)result(graph)
    class(kneighbors_classifier),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    real(dp),allocatable::graph(:,:)
    type(csr_matrix)::stored
    stored=self%kneighbors_graph_csr(x,mode,n_neighbors);graph=stored%to_dense()
  end function
  subroutine knr_query_dense(self,x,distances,indices,n_neighbors)
    class(kneighbors_regressor),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    integer::k
    if(.not.present(x).and.allocated(self%search_%sparse_x_))then
      call require(self%search_%metric_/='precomputed'.or.self%metric=='precomputed', &
        'sparse precomputed neighbor queries require the fitted constructor metric')
    end if
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    call dense_neighbor_query(self%search_,x,distances,indices,k,constructor_metric(self%metric,self%metric_object))
  end subroutine
  function knr_csr_graph_dense(self,x,mode,n_neighbors)result(graph)
    class(kneighbors_regressor),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    type(csr_matrix)::graph
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call self%kneighbors(x,distances,indices,n_neighbors)
    graph=neighbor_knn_csr(distances,indices,self%n_samples_fit_,mode)
  end function
  function knr_graph_dense(self,x,mode,n_neighbors)result(graph)
    class(kneighbors_regressor),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    real(dp),allocatable::graph(:,:)
    type(csr_matrix)::stored
    stored=self%kneighbors_graph_csr(x,mode,n_neighbors);graph=stored%to_dense()
  end function
  subroutine knr_query_csr(self,x,distances,indices,n_neighbors)
    class(kneighbors_regressor),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    integer::k
    call require(self%search_%metric_/='precomputed'.or.self%metric=='precomputed', &
      'sparse precomputed neighbor queries require the fitted constructor metric')
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    call self%search_%kneighbors(x,distances,indices,k)
  end subroutine
  function knr_csr_graph_csr(self,x,mode,n_neighbors)result(graph)
    class(kneighbors_regressor),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    type(csr_matrix)::graph
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call self%kneighbors(x,distances,indices,n_neighbors)
    graph=neighbor_knn_csr(distances,indices,self%n_samples_fit_,mode)
  end function
  function knr_graph_csr_query(self,x,mode,n_neighbors)result(graph)
    class(kneighbors_regressor),target,intent(inout)::self
    type(csr_matrix),target,intent(in)::x
    character(*),optional,intent(in)::mode
    integer,optional,intent(in)::n_neighbors
    real(dp),allocatable::graph(:,:)
    type(csr_matrix)::stored
    stored=self%kneighbors_graph_csr(x,mode,n_neighbors);graph=stored%to_dense()
  end function
  function rnc_graph_dense(self,x,radius,mode,sort_results)result(graph)
    class(radius_neighbors_classifier),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),optional,intent(in)::radius
    character(*),optional,intent(in)::mode
    logical,optional,intent(in)::sort_results
    type(csr_matrix)::graph
    real(dp)::r
    if(.not.present(x).and.allocated(self%sparse_x_))then
      call require(self%metric_/='precomputed'.or.self%metric=='precomputed', &
        'sparse precomputed radius queries require the fitted constructor metric')
    end if
    r=self%radius;if(present(radius))r=radius
    graph=supervised_radius_graph(self%x_,self%sparse_x_,self%metric_,self%p_,r,mode,sort_results,x=x,metric_object=self%metric_object_,metric_params=self%metric_params_,fitted=self%query_,fit_method=self%fit_method_,validation_metric=constructor_metric(self%metric,self%metric_object))
  end function
  function rnc_query_dense(self,x,radius,sort_results)result(rows)
    class(radius_neighbors_classifier),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),optional,intent(in)::radius
    logical,optional,intent(in)::sort_results
    type(radius_neighbor_row),allocatable::rows(:)
    type(csr_matrix)::graph
    graph=self%radius_neighbors_graph(x,radius,'distance',sort_results)
    rows=radius_graph_rows(graph)
  end function
  function rnc_graph_csr(self,x,radius,mode,sort_results)result(graph)
    class(radius_neighbors_classifier),target,intent(in)::self
    type(csr_matrix),target,intent(in)::x
    real(dp),optional,intent(in)::radius
    character(*),optional,intent(in)::mode
    logical,optional,intent(in)::sort_results
    type(csr_matrix)::graph
    real(dp)::r
    call require(self%metric_/='precomputed'.or.self%metric=='precomputed', &
      'sparse precomputed radius queries require the fitted constructor metric')
    r=self%radius;if(present(radius))r=radius
    graph=supervised_radius_graph(self%x_,self%sparse_x_,self%metric_,self%p_,r,mode,sort_results,x_csr=x,metric_object=self%metric_object_,metric_params=self%metric_params_,fitted=self%query_,fit_method=self%fit_method_)
  end function
  function rnc_query_csr(self,x,radius,sort_results)result(rows)
    class(radius_neighbors_classifier),target,intent(in)::self
    type(csr_matrix),target,intent(in)::x
    real(dp),optional,intent(in)::radius
    logical,optional,intent(in)::sort_results
    type(radius_neighbor_row),allocatable::rows(:)
    type(csr_matrix)::graph
    graph=self%radius_neighbors_graph(x,radius,'distance',sort_results)
    rows=radius_graph_rows(graph)
  end function
  function rnr_graph_dense(self,x,radius,mode,sort_results)result(graph)
    class(radius_neighbors_regressor),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),optional,intent(in)::radius
    character(*),optional,intent(in)::mode
    logical,optional,intent(in)::sort_results
    type(csr_matrix)::graph
    real(dp)::r
    if(.not.present(x).and.allocated(self%sparse_x_))then
      call require(self%metric_/='precomputed'.or.self%metric=='precomputed', &
        'sparse precomputed radius queries require the fitted constructor metric')
    end if
    r=self%radius;if(present(radius))r=radius
    graph=supervised_radius_graph(self%x_,self%sparse_x_,self%metric_,self%p_,r,mode,sort_results,x=x,metric_object=self%metric_object_,metric_params=self%metric_params_,fitted=self%query_,fit_method=self%fit_method_,validation_metric=constructor_metric(self%metric,self%metric_object))
  end function
  function rnr_query_dense(self,x,radius,sort_results)result(rows)
    class(radius_neighbors_regressor),target,intent(in)::self
    real(dp),target,optional,intent(in)::x(:,:)
    real(dp),optional,intent(in)::radius
    logical,optional,intent(in)::sort_results
    type(radius_neighbor_row),allocatable::rows(:)
    type(csr_matrix)::graph
    graph=self%radius_neighbors_graph(x,radius,'distance',sort_results)
    rows=radius_graph_rows(graph)
  end function
  function rnr_graph_csr(self,x,radius,mode,sort_results)result(graph)
    class(radius_neighbors_regressor),target,intent(in)::self
    type(csr_matrix),target,intent(in)::x
    real(dp),optional,intent(in)::radius
    character(*),optional,intent(in)::mode
    logical,optional,intent(in)::sort_results
    type(csr_matrix)::graph
    real(dp)::r
    call require(self%metric_/='precomputed'.or.self%metric=='precomputed', &
      'sparse precomputed radius queries require the fitted constructor metric')
    r=self%radius;if(present(radius))r=radius
    graph=supervised_radius_graph(self%x_,self%sparse_x_,self%metric_,self%p_,r,mode,sort_results,x_csr=x,metric_object=self%metric_object_,metric_params=self%metric_params_,fitted=self%query_,fit_method=self%fit_method_)
  end function
  function rnr_query_csr(self,x,radius,sort_results)result(rows)
    class(radius_neighbors_regressor),target,intent(in)::self
    type(csr_matrix),target,intent(in)::x
    real(dp),optional,intent(in)::radius
    logical,optional,intent(in)::sort_results
    type(radius_neighbor_row),allocatable::rows(:)
    type(csr_matrix)::graph
    graph=self%radius_neighbors_graph(x,radius,'distance',sort_results)
    rows=radius_graph_rows(graph)
  end function
  function radius_graph_rows(graph)result(rows)
    type(csr_matrix),intent(in)::graph
    type(radius_neighbor_row),allocatable::rows(:)
    integer::i,first,last
    allocate(rows(graph%n_rows))
    do i=1,graph%n_rows
      first=graph%indptr(i);last=graph%indptr(i+1)-1
      rows(i)%distances=graph%data(first:last);rows(i)%indices=graph%indices(first:last)
    end do
  end function
  function supervised_radius_graph(training,sparse_training,metric,p,radius,mode,sort_results,x,x_csr,validation_metric,metric_object,metric_params,fitted,fit_method)result(graph)
    real(dp),target,optional,intent(in)::training(:,:),x(:,:)
    type(csr_matrix),target,optional,intent(in)::sparse_training,x_csr
    character(*),intent(in)::metric
    real(dp),intent(in)::p,radius
    character(*),optional,intent(in)::mode,validation_metric
    logical,optional,intent(in)::sort_results
    type(csr_matrix)::graph
    type(csr_matrix),target::mutable_training
    type(neighbor_query_state),optional,intent(in)::fitted
    character(*),optional,intent(in)::fit_method
    type(neighbor_query_state)::query
    type(distance_metric),optional,intent(in)::metric_object
    type(neighbor_metric_parameters),optional,intent(in)::metric_params
    type(neighbor_metric_parameters)::constructor_params,resolved
    real(dp)::power
    logical::parameterized
    character(16)::kind,effective
    logical::sorted
    call require(present(training).or.present(sparse_training),'radius neighbors is not fitted')
    if(present(x))then
      if(present(validation_metric))then
        call check_neighbor_x(x,validation_metric)
      else
        call check_neighbor_x(x,metric)
      end if
    end if
    kind='connectivity';if(present(mode))kind=mode
    call require(kind=='connectivity'.or.kind=='distance','unknown graph mode')
    sorted=.false.;if(present(sort_results))sorted=sort_results.and.kind=='distance'
    if(present(fitted).and.present(fit_method))then
      if(fit_method/='brute')then
        call require(.not.present(x_csr),'tree neighbor queries require dense input')
        graph=fitted%radius_graph(training,x,radius,sort_results=sorted,allow_nan=.true.)
        if(kind=='connectivity')graph%data=1
        return
      end if
    end if
    call require(.not.present(metric_object),'brute radius queries require a named metric')
    if(present(metric_params))constructor_params=metric_params
    call constructor_params%resolve(metric,p,effective,power,resolved)
    parameterized=constructor_params%configured().or.any(metric==[character(16)::'seuclidean','mahalanobis'])
    if(present(sparse_training))then
      if(effective/='euclidean')call require(.not.resolved%configured(),'unsupported sparse named metric parameters')
      if(present(x_csr))then
        ! The CSR/CSR engine may normalize empty L1 rows in its owned fit.
        ! Keep public radius queries read-only with an owned sparse copy.
        mutable_training=sparse_training
        graph=sparse_radius_graph(mutable_training,x_csr,radius,effective,sorted,power)
      else
        graph=sparse_radius_graph(sparse_training,x,radius,effective,sorted,power)
      end if
    else if(parameterized.and.present(x_csr).and..not.resolved%configured())then
      ! An unweighted p override may reduce Minkowski to a standard metric.
      ! Its resolved kernel uses the ordinary sparse engine, without an object.
      graph=sparse_radius_graph(training,x_csr,radius,effective,sorted,power)
    else if(parameterized)then
      call query%fit(training,metric,p,'brute',30,1,metric_params=constructor_params)
      if(present(x_csr))then
        graph=query%radius_graph_csr(training,x_csr,radius,sort_results=sorted)
      else
        graph=query%radius_graph(training,x,radius=radius,sort_results=sorted,allow_nan=.true.)
      end if
    else if(present(x_csr))then
      graph=sparse_radius_graph(training,x_csr,radius,effective,sorted,power)
    else
      call query%fit(training,metric,p,'brute',30,1)
      graph=query%radius_graph(training,x,radius=radius,sort_results=sorted,allow_nan=.true.)
    end if
    if(kind=='connectivity')graph%data=1
  end function
end module
