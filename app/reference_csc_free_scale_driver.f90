program reference_csc_free_scale_driver
 use sklearn_common,only:dp
 use sklearn_csc,only:csc_matrix
 use sklearn_standard_scaling,only:scale,scale_inplace
 implicit none
 type(csc_matrix)::x,z
 integer::u,v,slots,copy,axis,center,standard
 logical::first,second
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)x%n_rows,x%n_cols,slots,copy,axis,center,standard
 allocate(x%indptr(x%n_cols+1),x%indices(slots),x%data(slots));read(u,*)x%indptr
 if(slots>0)then
  read(u,*)x%indices;read(u,*)x%data
 end if
 if(copy/=0)then
  z=scale(x,axis,center/=0,standard/=0,first,second)
 else
  call scale_inplace(x,axis,center/=0,standard/=0,first,second);z=x
 end if
 write(v,*)first,second
 call emit(x);call emit(z)
contains
 subroutine emit(a)
  type(csc_matrix),intent(in)::a
  write(v,*)size(a%data),a%nnz()
  write(v,*)a%indptr;write(v,*)a%indices
  write(v,'(*(es26.17e3,1x))')a%data
 end subroutine
end program
