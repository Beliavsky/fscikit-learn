program reference_csc_normalize_driver
 use sklearn_common,only:dp
 use sklearn_stateless_preprocessing,only:normalizer,binarizer,normalize,normalize_columns
 use sklearn_csc,only:csc_matrix,csr_from_csc
 use sklearn_sparse,only:csr_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 type(csc_matrix)::x,q,columns
 type(csr_matrix)::z,rows
 type(normalizer)::model
 type(binarizer)::binary
 type(feature_string),allocatable::names(:)
 real(dp),allocatable::scales(:),dense(:,:)
 integer::u,v,c,cases,action,kind,axis,rn,storage,i,features,ns
 integer,allocatable::before(:),after(:)
 real(dp)::threshold
 logical::named
 character(1024)::path
 character(32)::buffer
 character(3),parameter::kinds(0:3)=[character(3)::'l1','l2','max','bad']
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 call random_seed(size=ns);allocate(before(ns),after(ns));read(u,*)cases
 do c=1,cases
  read(u,*)action,kind,axis,rn,storage,threshold;call read_csc(x);call read_csc(q)
  call random_seed(get=before);if(allocated(scales))deallocate(scales)
  model=normalizer();model%norm=kinds(kind);binary=binarizer();binary%threshold=threshold;features=0
  select case(action)
  case(0)
   if(rn/=0)then
    z=normalize(x,kinds(kind),axis,scales)
   else
    z=normalize(x,kinds(kind),axis)
   end if
  case(1)
   if(rn/=0)then
    columns=normalize_columns(x,kinds(kind),scales)
   else
    columns=normalize_columns(x,kinds(kind))
   end if
  case(2);z=model%fit_transform(x);features=model%n_features_in_
  case(3);call model%fit(x);z=csr_from_csc(x);features=model%n_features_in_
  case(4);z=model%transform(q)
  case(5);call model%fit(x);z=model%transform(q);features=model%n_features_in_
  case(6)
   rows=csr_from_csc(x)
   select case(storage)
   case(0);dense=rows%to_dense();call binary%fit(dense)
   case(1);call binary%fit(rows)
   case(2);call binary%fit(x)
   end select
   z=rows;features=binary%n_features_in_
  end select
  write(v,*)'BEGIN',c
  if(action==1)then
   call emit_csc('result',columns)
  else
   call emit_csr('result',z)
  end if
  call emit_csc('input',x);call emit_csc('query',q)
  if(allocated(scales))then
   call emit('norms',scales)
  else
   call emit('norms',[real(dp)::])
  end if
  call emit('metadata',real([features],dp));named=.true.
  if(features>0)then
   if(action==6)then
    names=binary%get_feature_names_out()
   else
    names=model%get_feature_names_out()
   end if
   do i=1,size(names)
    write(buffer,'(a,i0)')'x',i-1;named=named.and.names(i)%text==trim(buffer)
   end do
  end if
  call random_seed(get=after);call emit('preserved',real([merge(1,0,named),merge(1,0,all(before==after))],dp))
  write(v,*)'END',c
 end do
contains
 subroutine read_csc(a)
  type(csc_matrix),intent(out)::a
  integer::n
  read(u,*)a%n_rows,a%n_cols,n;allocate(a%indptr(a%n_cols+1),a%indices(n),a%data(n))
  read(u,*)a%indptr;read(u,*)a%indices;read(u,*)a%data
 end subroutine
 subroutine emit_csc(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit_csr(name,a)
  character(*),intent(in)::name
  type(csr_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
end program
