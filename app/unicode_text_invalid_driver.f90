program unicode_text_invalid_driver
  use sklearn_unicode_text,only:unicode_encode
  use sklearn_hashing_text,only:hashing_vectorizer
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer
  use sklearn_feature_extraction,only:feature_string
  use sklearn_sparse,only:csr_matrix
  implicit none
  type(hashing_vectorizer)::hash
  type(count_vectorizer)::count
  type(tfidf_vectorizer)::tfidf
  type(feature_string)::docs(1)
  type(csr_matrix)::x
  character(32)::arg
  character(:),allocatable::text
  integer::which,kind
  call get_command_argument(1,arg);read(arg,*)which
  call get_command_argument(2,arg);read(arg,*)kind
  select case(which)
  case(0);text=achar(128)
  case(1);text=achar(194)
  case(2);text=achar(226)//achar(130)
  case(3);text=achar(194)//' '
  case(4);text=achar(192)//achar(128)
  case(5);text=achar(224)//achar(128)//achar(128)
  case(6);text=achar(240)//achar(128)//achar(128)//achar(128)
  case(7);text=achar(237)//achar(160)//achar(128)
  case(8);text=achar(244)//achar(144)//achar(128)//achar(128)
  case(9);text=achar(245)//achar(128)//achar(128)//achar(128)
  case(10);text=achar(254)
  case(11);text=achar(255)
  case(12);text=achar(240)//achar(159)//achar(152)
  case(13);text='valid text '//achar(128)
  case(14);text=unicode_encode([-1])
  case(15);text=unicode_encode([55296])
  case(16);text=unicode_encode([1114112])
  case(17)
    hash%stop_words=[achar(233)];call hash%fit();error stop 'bad stop word accepted'
  end select
  docs(1)%text=text
  select case(kind)
  case(0);x=hash%transform(docs)
  case(1);x=count%fit_transform_csr(docs)
  case(2);x=tfidf%fit_transform_csr(docs)
  end select
  error stop 'malformed UTF-8 unexpectedly accepted'
end program
