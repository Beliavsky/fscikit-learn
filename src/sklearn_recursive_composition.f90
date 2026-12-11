! Typed Pipeline/search adapters for sklearn 1.6.1 RFE/RFECV (BSD notices retained).
! Original owned-storage dispatch is MIT.
module sklearn_recursive_composition
  use sklearn_common,only:dp,require
  use sklearn_recursive_selection,only:rfe
  use sklearn_recursive_bases,only:recursive_supported
  use sklearn_matrix_regression,only:matrix_regressor_supported
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_feature_extraction,only:feature_string
  use sklearn_matrix_classification,only:classifier_metadata,classifier_matrix_response,matrix_classifier_method,matrix_classifier_supported
  use sklearn_response_storage,only:matrix_prediction
  implicit none
  private
  public::recursive_kind,recursive_method,recursive_fit_input,recursive_map_input,recursive_inverse_input
  public::recursive_predict_input,recursive_response_input,recursive_classes,recursive_score_input
  public::recursive_matrix_predict_input,recursive_matrix_score_input
contains
  integer function recursive_kind(model)result(kind)
    class(rfe),intent(in)::model
    kind=0;if(.not.allocated(model%estimator))return
    if(recursive_supported(model%estimator,.false.).or.matrix_regressor_supported(model%estimator))kind=2
    if(recursive_supported(model%estimator,.true.).or.matrix_classifier_supported(model%estimator))kind=1
  end function
  logical function recursive_method(model,method)result(available)
    class(rfe),intent(in)::model
    character(*),intent(in)::method
    available=.false.
    select case(method)
    case('fit','transform','fit_transform','inverse_transform','get_feature_names_out');available=.true.
    case('predict','score');available=recursive_kind(model)>0
    case('predict_proba','predict_log_proba','decision_function')
      if(recursive_kind(model)==1)available=matrix_classifier_method(model%estimator,method)
    end select
  end function
  function recursive_fit_input(model,x,names,do_transform,yr,yi,sample_weight,ym)result(z)
    class(rfe),intent(inout)::model
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::names(:)
    logical,intent(in)::do_transform
    real(dp),optional,intent(in)::yr(:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),optional,intent(in)::ym(:,:)
    integer,optional,intent(in)::yi(:)
    type(composition_matrix)::z
    character(:),allocatable::text(:)
    integer::i,width
    call require(present(yr).or.present(yi).or.present(ym),'Pipeline recursive selector requires a vector or matrix target')
    if(present(names))then
      width=0
      do i=1,size(names)
        call require(allocated(names(i)%text),'Pipeline recursive selector feature name is unallocated')
        width=max(width,len(names(i)%text))
      enddo
      allocate(character(width)::text(size(names)))
      do i=1,size(names);text(i)=names(i)%text;enddo
    endif
    if(allocated(x%dense))then
      if(present(ym))then
        call model%fit(x%dense,ym,feature_names=text,sample_weight=sample_weight)
      else if(present(yi))then
        call model%fit(x%dense,yi,feature_names=text,sample_weight=sample_weight)
      else
        call model%fit(x%dense,yr,feature_names=text,sample_weight=sample_weight)
      endif
    else
      if(present(ym))then
        call model%fit(x%sparse,ym,feature_names=text,sample_weight=sample_weight)
      else if(present(yi))then
        call model%fit(x%sparse,yi,feature_names=text,sample_weight=sample_weight)
      else
        call model%fit(x%sparse,yr,feature_names=text,sample_weight=sample_weight)
      endif
    endif
    if(do_transform)z=recursive_map_input(model,x)
  end function
  function recursive_map_input(model,x)result(z)
    class(rfe),intent(in)::model
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    if(allocated(x%dense))then
      z%dense=model%transform(x%dense)
    else
      z%sparse=model%transform(x%sparse)
    endif
  end function
  function recursive_inverse_input(model,x)result(z)
    use sklearn_csc,only:csr_from_csc
    class(rfe),intent(in)::model
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    if(allocated(x%dense))then
      z%dense=model%inverse_transform(x%dense)
    else
      z%sparse=csr_from_csc(model%inverse_transform(x%sparse));call z%set_source_format(2)
    endif
  end function
  function recursive_predict_input(model,x)result(y)
    class(rfe),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::y(:)
    if(allocated(x%dense))then
      y=model%predict(x%dense)
    else
      y=model%predict(x%sparse)
    endif
  end function
  function recursive_matrix_predict_input(model,x)result(y)
    class(rfe),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    if(allocated(x%dense))then
      y=model%predict_matrix(x%dense)
    else
      y=model%predict_matrix(x%sparse)
    endif
  end function
  real(dp)function recursive_matrix_score_input(model,x,y,weights)result(value)
    class(rfe),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::weights(:)
    if(allocated(x%dense))then
      value=model%score(x%dense,y,weights)
    else
      value=model%score(x%sparse,y,weights)
    endif
  end function
  function recursive_response_input(model,x,method)result(response)
    class(rfe),intent(in)::model
    type(composition_matrix),intent(in)::x
    character(*),intent(in)::method
    type(matrix_prediction)::response
    type(composition_matrix)::selected
    call require(allocated(model%estimator_),'RFE is not fitted')
    selected=recursive_map_input(model,x)
    if(allocated(selected%dense))then
      response=classifier_matrix_response(model%estimator_,selected%dense,method)
    else
      response=classifier_matrix_response(model%estimator_,selected%sparse,method)
    endif
  end function
  function recursive_classes(model)result(classes)
    class(rfe),intent(in)::model
    integer,allocatable::classes(:)
    type(matrix_prediction)::metadata
    call require(allocated(model%estimator_),'RFE is not fitted')
    metadata=classifier_metadata(model%estimator_)
    call require(allocated(metadata%array_classes),'RFE classifier has no native vector class metadata')
    classes=metadata%array_classes
  end function
  real(dp)function recursive_score_input(model,x,y,weights)result(value)
    class(rfe),intent(in)::model
    type(composition_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::weights(:)
    if(allocated(x%dense))then
      value=model%score(x%dense,y,weights)
    else
      value=model%score(x%sparse,y,weights)
    endif
  end function
end module
