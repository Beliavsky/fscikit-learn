program text_fixed_invalid_driver
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer
  use sklearn_feature_extraction,only:feature_string,feature_row
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(count_vectorizer)::model
  type(tfidf_vectorizer)::weighted
  type(feature_string)::missing(1)
  type(feature_row),allocatable::rows(:)
  type(csr_matrix)::x,z
  real(dp),allocatable::empty(:,:)
  character(32)::arg
  call get_command_argument(1,arg)
  select case(trim(arg))
  case('empty_vocab');call model%set_vocabulary([character(1)::])
  case('duplicate');call model%set_vocabulary([character(8)::'red','red'])
  case('repeated_index');call model%set_vocabulary([character(8)::'red','fox'],[0,0])
  case('index_gap');call model%set_vocabulary([character(8)::'red','fox'],[0,2])
  case('index_negative');call model%set_vocabulary([character(8)::'red','fox'],[0,-1])
  case('index_length');call model%set_vocabulary([character(8)::'red','fox'],[0])
  case('term_storage');call model%set_vocabulary(missing)
  case('inverse_unfitted');rows=model%inverse_transform(reshape([1._dp],[1,1]))
  case('inverse_rows')
    call model%set_vocabulary([character(8)::'red']);allocate(empty(0,1));rows=model%inverse_transform(empty)
  case('inverse_cols')
    call model%set_vocabulary([character(8)::'red']);allocate(empty(1,0));rows=model%inverse_transform(empty)
  case('inverse_nan')
    call model%set_vocabulary([character(8)::'red'])
    x=csr_from_arrays(1,1,[1,2],[1],[ieee_value(0._dp,ieee_quiet_nan)]);rows=model%inverse_transform(x)
  case('inverse_index')
    call model%set_vocabulary([character(8)::'red']);rows=model%inverse_transform(reshape([0._dp,1._dp],[1,2]))
  case('inverse_storage');call model%set_vocabulary([character(8)::'red']);rows=model%inverse_transform(x)
  case('tfidf_prefit');call weighted%set_vocabulary([character(8)::'red']);z=weighted%transform_csr(['red'])
  case('tfidf_empty')
    call weighted%set_vocabulary([character(8)::'red']);z=weighted%fit_transform_csr([character(8)::])
  end select
  error stop 'fixed text rejection unexpectedly accepted'
end program
