program test_embedding_storage
 use sklearn_tree_embedding,only:random_trees_embedding
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_csr,csr_from_csc
 use sklearn_common,only:dp,require
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 type(random_trees_embedding)::model
 type(csr_matrix)::a,encoded,path,query
 type(csc_matrix)::c
 type(legacy_random_state)::stream
 real(dp),allocatable::x(:,:),dense(:,:)
 integer,allocatable::leaves(:,:),indicator(:,:),pointer(:)
 integer::i,j,form,method,bad,borrow,n,k
 character(32)::mode,arg
 call get_command_argument(1,mode)
 call stream%seed(42);model%n_estimators=3;model%max_depth=3;model%random_state=7
 if(mode=='memory')then
  call get_command_argument(2,arg);read(arg,*)form
  n=512;a%n_rows=n;a%n_cols=200000
  allocate(a%indptr(n+1),a%indices(3*n),a%data(3*n));a%indptr(1)=1
  do i=1,n
   a%indptr(i+1)=3*i+1
   a%indices(3*i-2:3*i)=[1,50001,200000]
   a%data(3*i-2:3*i)=[sin(real(i,dp)),cos(.37_dp*i),real(i,dp)/n]
  end do
  if(form==1)then
   encoded=model%fit_transform_csr(a,random_state=stream);path=model%decision_path_csr(a)
   leaves=model%apply(a)
  else
   c=csc_from_csr(a);encoded=model%fit_transform_csr(c,random_state=stream)
   path=model%decision_path_csr(c);leaves=model%apply(c)
  end if
  call require(encoded%nnz()==n*3.and.all(path%data==1),'wide sparse input encoding/path')
  print *,'dense_input_bytes',int(n,int64)*a%n_cols*8
  print *,'Wide sparse embedding input: PASS'
  stop
 end if
 allocate(x(19,3))
 do j=1,3
  do i=1,19
   x(i,j)=sin(real(i*j,dp));if(mod(i+j,3)==0)x(i,j)=0
  end do
 end do
 a=csr_from_dense(x);c=csc_from_csr(a)
 if(mode=='guard')then
  call get_command_argument(2,arg);read(arg,*)bad
  call get_command_argument(3,arg);read(arg,*)form
  call get_command_argument(4,arg);read(arg,*)method
  call get_command_argument(5,arg);read(arg,*)borrow
  if(method>=3)call model%fit(x)
  select case(bad)
  case(0);a%data(1)=ieee_value(0._dp,ieee_quiet_nan)
  case(1);a%data(1)=ieee_value(0._dp,ieee_positive_inf)
  case(2);a%data(1)=huge(0._dp)
  end select
  c=csc_from_csr(a)
  if(method==8)then
   model%warm_start=.true.;model%n_estimators=4
  end if
  if(form==1)then
   select case(method)
   case(0)
    if(borrow==1)then
     call model%fit(a,random_state=stream)
    else
     call model%fit(a)
    end if
   case(1)
    if(borrow==1)then
     dense=model%fit_transform(a,random_state=stream)
    else
     dense=model%fit_transform(a)
    end if
   case(2)
    if(borrow==1)then
     encoded=model%fit_transform_csr(a,random_state=stream)
    else
     encoded=model%fit_transform_csr(a)
    end if
   case(3)
    leaves=model%apply(a)
   case(4)
    dense=model%transform(a)
   case(5)
    encoded=model%transform_csr(a)
   case(6)
    indicator=model%decision_path(a)
   case(7)
    path=model%decision_path_csr(a)
   case(8)
    if(borrow==1)then
     call model%fit(a,random_state=stream)
    else
     call model%fit(a)
    end if
   end select
  else if(form==2)then
   select case(method)
   case(0)
    if(borrow==1)then
     call model%fit(c,random_state=stream)
    else
     call model%fit(c)
    end if
   case(1)
    if(borrow==1)then
     dense=model%fit_transform(c,random_state=stream)
    else
     dense=model%fit_transform(c)
    end if
   case(2)
    if(borrow==1)then
     encoded=model%fit_transform_csr(c,random_state=stream)
    else
     encoded=model%fit_transform_csr(c)
    end if
   case(3)
    leaves=model%apply(c)
   case(4)
    dense=model%transform(c)
   case(5)
    encoded=model%transform_csr(c)
   case(6)
    indicator=model%decision_path(c)
   case(7)
    path=model%decision_path_csr(c)
   case(8)
    if(borrow==1)then
     call model%fit(c,random_state=stream)
    else
     call model%fit(c)
    end if
   end select
  end if
  error stop 'bad sparse input accepted'
 end if
 do form=1,2
  model%warm_start=.false.
  if(form==1)then
   encoded=model%fit_transform_csr(a,random_state=stream)
   dense=model%transform(a);leaves=model%apply(a)
   path=model%decision_path_csr(a,pointer);indicator=model%decision_path(a)
  else
   dense=model%fit_transform(c,random_state=stream)
   encoded=model%transform_csr(c);leaves=model%apply(c)
   path=model%decision_path_csr(c,pointer);indicator=model%decision_path(c)
  end if
  call require(all(dense==encoded%to_dense()),'sparse fit encoding output layouts')
  call require(all(dense==model%transform(x)),'sparse-fitted model dense/sparse queries')
  call require(all(leaves==model%apply(x)),'sparse leaf assignments')
  call require(all(path%to_dense()==real(indicator,dp)),'sparse input decision path output layouts')
  call require(all(pointer==model%node_offsets_),'sparse path offsets')
 end do
 print *,'Embedding CSR/CSC fitting, queries, paths and streams: PASS'
end program
