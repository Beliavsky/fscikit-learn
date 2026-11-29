program text_accents_invalid_driver
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer,strip_accents_unicode,strip_accents_ascii
  use sklearn_hashing_text,only:hashing_vectorizer
  use sklearn_sparse,only:csr_matrix
  use sklearn_text_accents,only:strip_accent_points
  implicit none
  type(count_vectorizer)::count
  type(tfidf_vectorizer)::tfidf
  type(hashing_vectorizer)::hash
  type(csr_matrix)::x
  character(12)::arg
  character(:),allocatable::out
  integer,allocatable::points(:)
  call get_command_argument(1,arg)
  select case(trim(arg))
  case('hash');hash%strip_accents='invalid';x=hash%transform(['valid text'])
  case('count');count%strip_accents='invalid';x=count%fit_transform_csr(['valid text'])
  case('tfidf');tfidf%strip_accents='invalid';x=tfidf%fit_transform_csr(['valid text'])
  case('unicode');out=strip_accents_unicode(achar(233))
  case('ascii');out=strip_accents_ascii(achar(233))
  case('point');points=strip_accent_points([55296],.false.)
  case default;error stop 'unknown invalid accent case'
  end select
  error stop 'invalid accent input accepted'
end program
