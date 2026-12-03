program test_label_indicator_sparse
  use sklearn_label_binarization,only:label_binarizer
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(label_binarizer)::model,copy
  type(csr_matrix)::train,query,encoded,inverse
  integer(int64),allocatable::dense(:,:)
  integer,allocatable::restored(:,:)
  character(30)::mode
  call get_command_argument(1,mode)
  train=csr_from_arrays(2,3,[1,4,5],[3,1,3,2],[1._dp,0._dp,1._dp,1._dp])
  if(len_trim(mode)>0) then
    select case(trim(mode))
    case('unfitted')
      dense=model%transform(train)
    case('one_column')
      train=csr_from_arrays(2,1,[1,2,3],[1,1],[0._dp,1._dp]);call model%fit(train)
    case('nonindicator')
      train%data=[2._dp,3._dp,2._dp,3._dp];call model%fit(train)
    case('continuous')
      train%data=.5_dp;call model%fit(train)
    case('vector_fit')
      call model%fit([0,1]);encoded=model%transform_csr(train)
    case('bad_index')
      train%indices(1)=4;call model%fit(train)
    case('empty')
      train=csr_from_arrays(0,3,[1],[integer::],[real(dp)::]);call model%fit(train)
    end select
    error stop 'guard unexpectedly returned'
  end if
  dense=model%fit_transform(train)
  call require(model%sparse_input_.and.model%y_type_=='multilabel-indicator','sparse fitted metadata')
  call require(all(model%classes_==[0,1,2]),'sparse fitted indicator classes')
  call require(all(dense==reshape([0_int64,0_int64,0_int64,1_int64,2_int64,0_int64],[2,3])), &
    'sparse dense encoding sums duplicates and preserves zeros')
  restored=model%inverse_transform_indicator(dense)
  inverse=model%inverse_transform_indicator_csr(dense)
  call require(all(restored==int(inverse%to_dense())),'int64 output feeds both inverse adapters')
  encoded=model%fit_transform_csr(train)
  call require(all(encoded%indptr==train%indptr).and.all(encoded%indices==train%indices), &
    'sparse encoding preserves raw layout')
  call require(all(encoded%data==train%data),'pos_label one retains explicit stored values')
  model%pos_label=5;encoded=model%transform_csr(train)
  call require(all(encoded%data==5),'nonunit positive code changes explicit zeros too')
  copy=model;call model%fit([7,9,7])
  call require(.not.model%sparse_input_.and.copy%sparse_input_,'sparse metadata belongs to fitted snapshot')
  query=csr_from_dense(reshape([0._dp,2._dp,0._dp,0._dp,0._dp,2._dp],[2,3]))
  dense=copy%transform(query)
  call require(all(dense==5_int64*int(query%to_dense()/2,int64)),'sparse query uses owned fitted classes')
  train%data=2._dp**40;copy%pos_label=1;dense=copy%fit_transform(train)
  call require(dense(1,3)==2_int64**41,'sparse dense result retains int64 values beyond default integer')
  call copy%fit(reshape([0,1,1,0],[2,2]))
  call require(.not.copy%sparse_input_,'dense matrix refit resets sparse metadata')
  call require(all(train%indices==[3,1,3,2]).and.all(train%indptr==[1,4,5]),'sparse input layout preserved')
  print *, 'LabelBinarizer CSR target tests passed'
end program
