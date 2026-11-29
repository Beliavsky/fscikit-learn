program text_csr_invalid_driver
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_transformer
  use sklearn_feature_extraction,only:feature_string
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(count_vectorizer)::count
  type(tfidf_transformer)::tf
  type(feature_string)::missing(1)
  type(feature_string),allocatable::large(:)
  type(csr_matrix)::matrix,x
  real(dp),allocatable::out(:,:)
  character(32)::arg,word
  integer::i
  call get_command_argument(1,arg)
  select case(trim(arg))
  case('unfitted');matrix=count%transform_csr([character(8)::'red fox'])
  case('empty');call count%fit([character(8)::'a I z'])
  case('min_zero');count%min_df=0;call count%fit([character(8)::'red fox'])
  case('min_fraction');count%min_df_fraction=1.1_dp;call count%fit([character(8)::'red fox'])
  case('min_nan');count%min_df_fraction=ieee_value(0._dp,ieee_quiet_nan);call count%fit([character(8)::'red fox'])
  case('df_conflict');count%min_df=2;count%max_df_count=1;call count%fit([character(8)::'red fox','blue dog'])
  case('features');count%max_features=-1;call count%fit([character(8)::'red fox'])
  case('analyzer');count%analyzer='bad';call count%fit([character(8)::'red fox'])
  case('grams');count%ngram_min=3;count%ngram_max=1;call count%fit([character(8)::'red fox'])
  case('idf_unfitted');out=tf%transform(reshape([1._dp],[1,1]))
  case('idf_norm');tf%norm='bad';call tf%fit(reshape([1._dp],[1,1]))
  case('idf_width');call tf%fit(reshape([1._dp,2._dp],[1,2]));out=tf%transform(reshape([1._dp],[1,1]))
  case('idf_finite');call tf%fit(reshape([ieee_value(0._dp,ieee_quiet_nan)],[1,1]))
  case('idf_zero')
    tf%sublinear_tf=.true.;x=csr_from_arrays(1,1,[1,2],[1],[0._dp]);matrix=tf%fit_transform(x)
  case('idf_storage');call tf%fit(x)
  case('unallocated');call count%fit(missing)
  case('ascii');call count%fit([character(8)::'caf'//achar(233)])
  case('capacity')
    allocate(large(50000))
    do i=1,size(large);write(word,'("word",i8.8)')i;large(i)%text=trim(word);end do
    out=count%fit_transform(large)
  end select
  error stop 'text CSR rejection unexpectedly accepted'
end program
