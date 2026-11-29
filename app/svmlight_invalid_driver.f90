program svmlight_invalid_driver
  use sklearn_common, only: dp
  use sklearn_sparse, only: csr_matrix,csr_from_dense
  use sklearn_svmlight
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(csr_matrix) :: x
  type(svmlight_dataset) :: data
  type(svmlight_dataset), allocatable :: datasets(:)
  real(dp) :: a(2,2),y(2)
  character(64) :: mode
  character(4096) :: path
  call get_command_argument(1,mode);call get_command_argument(2,path)
  a=1;y=[1._dp,2._dp];x=csr_from_dense(a)
  select case(trim(mode))
  case('x_nan')
    x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call dump_svmlight_file(x,y,trim(path))
  case('x_inf')
    a(1,1)=ieee_value(0._dp,ieee_positive_inf);call dump_svmlight_file(a,y,trim(path))
  case('y_nan')
    y(1)=ieee_value(0._dp,ieee_quiet_nan);call dump_svmlight_file(x,y,trim(path))
  case('qid_length');call dump_svmlight_file(x,y,trim(path),query_id=[1_int64])
  case('qid_kind');call dump_svmlight_file(x,y,trim(path),query_id=y)
  case('target_length');call dump_svmlight_file(x,y(:1),trim(path))
  case('matrix_columns');call dump_svmlight_file(x,a,trim(path))
  case('multi_vector');call dump_svmlight_file(x,y,trim(path),multilabel=.true.)
  case('empty_rows');call dump_svmlight_file(a(:0,:),y(:0),trim(path))
  case('empty_columns');call dump_svmlight_file(a(:,:0),y,trim(path))
  case('comment_nul');call dump_svmlight_file(x,y,trim(path),comment=achar(0))
  case('csr_index')
    x%indices(1)=0;call dump_svmlight_file(x,y,trim(path))
  case('features_zero');data=load_svmlight_file(trim(path),n_features=0)
  case('base_kind');data=load_svmlight_file(trim(path),zero_based=3)
  case('base_text');data=load_svmlight_file(trim(path),zero_based='invalid')
  case('no_files');datasets=load_svmlight_files([character(1) ::])
  case('offset_negative');data=load_svmlight_file(trim(path),n_features=1,offset=-1_int64)
  case('range_overflow');data=load_svmlight_file(trim(path),n_features=1,offset=huge(1_int64),length=1_int64)
  case('missing');data=load_svmlight_file(trim(path)//'.missing')
  case('index_width');data=load_svmlight_file(trim(path))
  end select
end program
