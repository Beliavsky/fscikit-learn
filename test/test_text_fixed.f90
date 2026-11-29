program test_text_fixed
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer
  use sklearn_feature_extraction,only:feature_string,feature_row
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  implicit none
  type(count_vectorizer)::model,copy
  type(tfidf_vectorizer)::weighted
  type(feature_string)::terms(3)
  type(feature_string),allocatable::names(:)
  type(feature_row),allocatable::rows(:)
  type(csr_matrix)::x,raw
  real(dp),allocatable::dense(:,:)
  terms(1)%text='red';terms(2)%text='fox';terms(3)%text='blue'
  call model%set_vocabulary(terms,[2,0,1]);terms(1)%text='changed'
  names=model%get_feature_strings_out()
  call require(model%fixed_vocabulary_.and.names(1)%text=='fox'.and.names(3)%text=='red','fixed zero-based mapping')
  x=model%transform_csr([character(24)::'red fox blue red','unknown'])
  dense=x%to_dense();call require(all(dense(1,:)==[1,1,2]).and.all(dense(2,:)==0),'prefit fixed transform')
  model%min_df=100;model%max_df_count=1;model%max_features=1
  x=model%fit_transform_csr([character(24)::'red fox blue red'])
  call require(x%n_cols==3.and.sum(x%data)==4,'fixed vocabulary ignores DF pruning and feature limit')
  copy=model;call model%clear_vocabulary()
  call require(.not.model%fixed_vocabulary_.and..not.allocated(model%vocabulary_),'clear fixed configuration')
  model%min_df=1;model%max_df_count=-1;model%max_features=0
  call model%fit([character(24)::'new words only'])
  names=model%get_feature_strings_out();call require(names(1)%text=='new','clear then learned vocabulary')
  names=copy%get_feature_strings_out();call require(names(1)%text=='fox','model clone owns fixed lookup')
  raw=csr_from_arrays(1,5,[1,5],[2,2,5,1],[1._dp,-1._dp,0._dp,2._dp])
  rows=copy%inverse_transform(raw)
  call require(size(rows(1)%tokens)==3.and.rows(1)%tokens(1)%text=='blue'.and. &
    rows(1)%tokens(3)%text=='fox','sparse inverse preserves duplicate nonzeros and storage order')
  rows=copy%inverse_transform(raw%to_dense())
  call require(size(rows(1)%tokens)==1.and.rows(1)%tokens(1)%text=='fox','dense inverse uses actual nonzeros')
  terms(1)%text='a ';terms(2)%text='a';terms(3)%text=''
  model%analyzer='char';model%ngram_max=2;call model%set_vocabulary(terms)
  x=model%transform_csr([character(2)::'a ']);rows=model%inverse_transform(reshape([1._dp,1._dp,1._dp],[1,3]))
  call require(len(rows(1)%tokens(1)%text)==2.and.len(rows(1)%tokens(3)%text)==0,'exact fixed feature lengths')
  terms(1)%text='red'//achar(0);terms(2)%text='fox';terms(3)%text=achar(0)
  call model%set_vocabulary(terms);names=model%get_feature_strings_out()
  rows=model%inverse_transform(reshape([1._dp,0._dp,1._dp],[1,3]))
  call require(len(names(1)%text)==4.and.rows(1)%tokens(1)%text=='red'.and. &
    len(rows(1)%tokens(2)%text)==0,'Source inverse Unicode conversion trims trailing NUL only')
  weighted%tfidf%norm='none';call weighted%set_vocabulary([character(8)::'fox','red'])
  x=weighted%fit_transform_csr([character(16)::'fox red'])
  call require(allocated(weighted%tfidf%idf_),'fixed TF-IDF fitting')
  call weighted%set_vocabulary([character(8)::'blue','fox'])
  call require(.not.allocated(weighted%tfidf%idf_).and.weighted%tfidf%norm=='none','setter invalidates weights, keeps controls')
  print *,'fixed text vocabulary, ownership, inverse and refit: PASS'
end program
