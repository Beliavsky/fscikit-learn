program test_label_indicator
  use sklearn_label_binarization,only:label_binarizer
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_negative_inf
  implicit none
  type(label_binarizer)::model,copy
  type(csr_matrix)::encoded,scores,inverse
  integer,allocatable::z(:,:),y(:,:)
  integer::train(3,3),wide(1,100000)
  character(30)::mode
  call get_command_argument(1,mode)
  train=reshape([0,1,0,1,0,0,0,1,1],[3,3])
  if(len_trim(mode)>0) then
    select case(trim(mode))
    case('unfitted')
      z=model%transform(train)
    case('multioutput')
      call model%fit(reshape([0,1,2,3],[2,2]))
    case('vector_fit')
      call model%fit([0,1]);z=model%transform(train)
    case('inverse_width')
      call model%fit(train);z=model%inverse_transform_indicator(reshape([0,1],[1,2]))
    case('vector_inverse')
      call model%fit([0,1]);z=model%inverse_transform_indicator(train)
    case('empty')
      call model%fit(train(:0,:))
    case('sparse_labels')
      model%neg_label=-1;encoded=model%fit_transform_csr(train)
    end select
    error stop 'guard unexpectedly returned'
  end if
  z=model%fit_transform(train)
  call require(all(z==train),'indicator fit transform preserves dense 0/1 input')
  call require(all(model%classes_==[0,1,2]).and.model%y_type_=='multilabel-indicator','indicator fitted state')
  copy=model;call model%fit([7,9,7])
  call require(all(copy%classes_==[0,1,2]),'indicator fit owns classes across refits')
  model=copy;encoded=model%transform_csr(train)
  call require(all(int(encoded%to_dense())==train),'indicator CSR output round trip')
  model%neg_label=-3;model%pos_label=5
  z=model%transform(train);y=model%inverse_transform_indicator(z)
  call require(all(y==train),'indicator integer inverse with custom codes')
  ! Source sparse thresholding with a positive cut acts on raw stored entries;
  ! at a zero/negative cut it first sums duplicates in dense storage.
  scores=csr_from_arrays(1,3,[1,4],[2,2,3],[.75_dp,-.75_dp,0._dp])
  inverse=model%inverse_transform_indicator_csr(scores,.5_dp)
  call require(all(inverse%indices==[2]).and.all(inverse%data==1),'positive sparse cut uses stored entries')
  inverse=model%inverse_transform_indicator_csr(scores,0._dp)
  call require(inverse%nnz()==0,'zero sparse cut sums duplicates first')
  inverse=model%inverse_transform_indicator_csr(scores,-.5_dp)
  call require(inverse%nnz()==3,'negative sparse cut selects implicit zeros')
  scores=csr_from_arrays(1,3,[1,4],[1,2,3],[ieee_value(0._dp,ieee_quiet_nan), &
    ieee_value(0._dp,ieee_positive_inf),ieee_value(0._dp,ieee_negative_inf)])
  inverse=model%inverse_transform_indicator_csr(scores)
  call require(all(inverse%indices==[2]),'optimized sparse count quietly compares NaN scores')
  z=model%inverse_transform_indicator(scores%to_dense())
  call require(all(z(1,:)==[0,1,0]),'optimized dense inverse quietly compares NaN scores')
  inverse=model%inverse_transform_indicator_csr(scores,ieee_value(0._dp,ieee_quiet_nan))
  call require(inverse%nnz()==0,'NaN inverse threshold selects no entries')
  ! Large feature width must not allocate a dense score matrix for a positive cut.
  model%neg_label=0;model%pos_label=1
  wide=0;wide(1,100000)=1;call model%fit(wide)
  scores=csr_from_arrays(2,100000,[1,2,2],[100000],[1._dp])
  inverse=model%inverse_transform_indicator_csr(scores)
  call require(inverse%n_cols==100000.and.inverse%nnz()==1,'wide sparse inverse remains sparse')
  call require(all(train==reshape([0,1,0,1,0,0,0,1,1],[3,3])),'indicator inputs preserved')
  print *, 'LabelBinarizer indicator tests passed'
end program
