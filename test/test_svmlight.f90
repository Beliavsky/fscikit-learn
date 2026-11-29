program test_svmlight
  use sklearn_common, only: dp,require
  use sklearn_svmlight
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan,ieee_is_finite
  use, intrinsic :: ieee_exceptions, only: ieee_overflow,ieee_get_flag,ieee_get_halting_mode
  implicit none
  type(svmlight_dataset) :: data,back
  type(svmlight_dataset), allocatable :: paired(:)
  real(dp), allocatable :: dense(:,:)
  integer :: unit,ios
  logical :: exists,flag_before,flag_after,halt_before,halt_after
  character(*), parameter :: input='fsklearn_svmlight_native_input.svm',output='fsklearn_svmlight_native_output.svm'
  inquire(file=output,exist=exists);call require(.not.exists,'test output must not already exist')
  open(newunit=unit,file=input,status='new',action='write',iostat=ios)
  call require(ios==0,'create private SVMlight test input')
  write(unit,'(a)') '# comment'
  write(unit,'(a)') '2 qid:17 1:0 3:2.5 # inline'
  write(unit,'(a)') '-1 2:-3'
  write(unit,'(a)') '0 qid:-2'
  close(unit)
  data=load_svmlight_file(input,query_id=.true.)
  call require(data%x%n_rows==3.and.data%x%n_cols==3,'auto one-based dimensions')
  call require(all(data%x%indices==[1,3,2]).and.size(data%x%data)==3,'CSR keeps explicit zero')
  call require(all(data%x%indptr==[1,3,4,4]),'empty final feature row')
  call require(all(data%y==[2._dp,-1._dp,0._dp]),'ordinary target values')
  call require(all(data%query_id==[17_int64,-2_int64]),'missing qids are omitted like Source')
  call dump_svmlight_file(data%x,data%y,output,zero_based=.false.,query_id=[17_int64,18_int64,-2_int64])
  back=load_svmlight_file(output,n_features=3,zero_based=.false.,query_id=.true.)
  call require(all(back%x%data==data%x%data).and.all(back%y==data%y),'sparse roundtrip')
  call require(all(back%x%indices==data%x%indices),'sparse roundtrip columns')
  paired=load_svmlight_files([character(len=max(len(input),len(output))) :: input,output],n_features=7)
  call require(all(paired%x%n_cols==7),'shared explicit feature width')
  open(newunit=unit,file=input,status='old');close(unit,status='delete')
  open(newunit=unit,file=output,status='old');close(unit,status='delete')
  open(newunit=unit,file=input,status='new',action='write')
  write(unit,'(a)') '3,1,1 0:2 2:0'
  write(unit,'(a)') '1:-4'
  close(unit)
  data=load_svmlight_file(input,multilabel=.true.)
  call require(data%multilabel.and.size(data%y)==0.and.size(data%labels)==2,'multilabel storage')
  call require(all(data%labels(1)%values==[1._dp,1._dp,3._dp]),'sorted duplicate labels retained')
  call require(size(data%labels(2)%values)==0,'feature-first empty label set')
  dense=data%x%to_dense()
  call dump_svmlight_file(dense,reshape([0._dp,1._dp,1._dp,0._dp],[2,2]),output,multilabel=.true.)
  back=load_svmlight_file(output,multilabel=.true.,n_features=3,zero_based=.true.)
  call require(all(back%labels(1)%values==[1._dp]).and.all(back%labels(2)%values==[0._dp]),'indicator labels are zero-based')
  open(newunit=unit,file=input,status='old');close(unit,status='delete')
  open(newunit=unit,file=output,status='old');close(unit,status='delete')
  open(newunit=unit,file=input,status='new',action='write')
  write(unit,'(a)') '2,NaN,1 1:1e999 2:-1e-999'
  close(unit)
  call ieee_get_flag(ieee_overflow,flag_before);call ieee_get_halting_mode(ieee_overflow,halt_before)
  data=load_svmlight_file(input,multilabel=.true.)
  call ieee_get_flag(ieee_overflow,flag_after);call ieee_get_halting_mode(ieee_overflow,halt_after)
  call require(flag_before.eqv.flag_after,'real parser preserves overflow flag')
  call require(halt_before.eqv.halt_after,'real parser preserves overflow halting mode')
  call require(.not.ieee_is_finite(data%x%data(1)).and.data%x%data(2)==0,'quiet literal overflow and underflow')
  call require(ieee_is_nan(data%labels(1)%values(2)),'quiet Python NaN label placement')
  open(newunit=unit,file=input,status='old');close(unit,status='delete')
  print *, 'SVMlight loading and sparse/dense writing: PASS'
end program
