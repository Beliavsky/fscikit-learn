program reference_csc_binary_driver
 use sklearn_common,only:dp
 use sklearn_stateless_preprocessing,only:binarizer,binarize,binarize_inplace,add_dummy_feature
 use sklearn_csc,only:csc_matrix
 use sklearn_feature_extraction,only:feature_string
 implicit none
 type(csc_matrix)::x,q,z
 type(binarizer)::model
 type(feature_string),allocatable::names(:)
 integer::u,v,c,ncases,action,i,ns
 integer,allocatable::before(:),after(:)
 real(dp)::threshold,amount
 logical::named
 character(1024)::path
 character(32)::buffer
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 call random_seed(size=ns);allocate(before(ns),after(ns));read(u,*)ncases
 do c=1,ncases
  read(u,*)action,threshold,amount;call read_csc(x);call read_csc(q);call random_seed(get=before)
  model=binarizer();model%threshold=threshold
  select case(action)
  case(0);z=binarize(x,threshold)
  case(1);call binarize_inplace(x,threshold);z=x
  case(2);z=model%fit_transform(x)
  case(3);call model%fit(x);z=x
  case(4);z=model%transform(q)
  case(5);z=add_dummy_feature(x,amount)
  case(6);call model%fit(x);z=model%transform(q)
  end select
  write(v,*)'BEGIN',c
  call emit_sparse('result',z);call emit_sparse('input',x);call emit_sparse('query',q)
  call emit('metadata',real([model%n_features_in_],dp));named=.true.
  if(model%n_features_in_>0)then
   names=model%get_feature_names_out()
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
 subroutine emit_sparse(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
end program
