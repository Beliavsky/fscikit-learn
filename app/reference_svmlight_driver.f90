program reference_svmlight_driver
  use sklearn_common, only: dp,require
  use sklearn_sparse, only: csr_matrix
  use sklearn_svmlight
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  type(svmlight_dataset), allocatable :: data(:)
  type(csr_matrix) :: before_dump
  real(dp), allocatable :: dense(:,:),targets(:,:)
  integer :: nfiles,features,mode,multi,query,i,j,k,dump_kind,base,unit,lo,hi
  integer(int64) :: offset,length
  integer(int64), allocatable :: dump_queries(:)
  character(4096), allocatable :: paths(:)
  character(4096) :: output
  character(:), allocatable :: header
  read(*,*) nfiles,features,mode,multi,query,offset,length,dump_kind,base
  allocate(paths(nfiles))
  do i=1,nfiles
    read(*,'(a)') paths(i)
  end do
  if(features==0) then
    select case(mode)
    case(-1);data=load_svmlight_files(paths,multilabel=multi==1,query_id=query==1,offset=offset,length=length)
    case(0);data=load_svmlight_files(paths,multilabel=multi==1,query_id=query==1,zero_based=.false.,offset=offset,length=length)
    case(1);data=load_svmlight_files(paths,multilabel=multi==1,query_id=query==1,zero_based=.true.,offset=offset,length=length)
    end select
  else
    select case(mode)
    case(-1);data=load_svmlight_files(paths,features,multi==1,query_id=query==1,offset=offset,length=length)
    case(0);data=load_svmlight_files(paths,features,multi==1,.false.,query==1,offset,length)
    case(1);data=load_svmlight_files(paths,features,multi==1,.true.,query==1,offset,length)
    end select
  end if
  do i=1,size(data)
    write(*,*) 'BEGIN'
    write(*,*) 'shape',data(i)%x%n_rows,data(i)%x%n_cols
    write(*,*) 'indptr',data(i)%x%indptr
    write(*,*) 'indices',data(i)%x%indices
    write(*,'(a,*(es26.17e3,1x))') 'values ',data(i)%x%data
    write(*,'(a,*(es26.17e3,1x))') 'target ',data(i)%y
    write(*,*) 'query',data(i)%query_id
    if(multi==1) then
      write(*,*) 'label_sizes',(size(data(i)%labels(j)%values),j=1,size(data(i)%labels))
      write(*,'(a,*(es26.17e3,1x))') 'labels ',(data(i)%labels(j)%values,j=1,size(data(i)%labels))
    end if
    write(*,*) 'END'
  end do
  if(dump_kind>0) then
    read(*,'(a)') output
    header='sample comment'//achar(10)//'second line'
    allocate(dump_queries(data(1)%x%n_rows))
    do j=1,size(dump_queries)
      dump_queries(j)=1099511627776_int64+j
      if(mod(j,2)==1) dump_queries(j)=-dump_queries(j)
    end do
    if(dump_kind==2) then
      do j=1,data(1)%x%n_rows
        lo=data(1)%x%indptr(j);hi=data(1)%x%indptr(j+1)-1
        data(1)%x%indices(lo:hi)=data(1)%x%indices(hi:lo:-1)
        data(1)%x%data(lo:hi)=data(1)%x%data(hi:lo:-1)
      end do
    end if
    before_dump=data(1)%x
    if(multi==1) then
      allocate(targets(data(1)%x%n_rows,4));targets=0
      do j=1,size(targets,1)
        do k=1,4
          if(mod(j+2*k,3)==0) targets(j,k)=2
        end do
      end do
      if(dump_kind==1) then
        dense=data(1)%x%to_dense()
        call dump_svmlight_file(dense,targets,trim(output),zero_based=base==0,comment=header, &
          multilabel=.true.,query_id=dump_queries)
      else
        call dump_svmlight_file(data(1)%x,targets,trim(output),zero_based=base==0,comment=header, &
          multilabel=.true.,query_id=dump_queries)
      end if
    else
      if(dump_kind==1) then
        dense=data(1)%x%to_dense()
        call dump_svmlight_file(dense,data(1)%y,trim(output),zero_based=base==0,comment=header,query_id=dump_queries)
      else
        call dump_svmlight_file(data(1)%x,data(1)%y,trim(output),zero_based=base==0,comment=header,query_id=dump_queries)
      end if
    end if
    call require(all(data(1)%x%indices==before_dump%indices),'SVMlight writer preserves caller column order')
    call require(all(data(1)%x%data==before_dump%data),'SVMlight writer preserves caller values')
  end if
end program
