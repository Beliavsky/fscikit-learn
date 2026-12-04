program reference_missing_indicator_driver
 use sklearn_common,only:dp,require
 use sklearn_missing_indicator,only:missing_indicator
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(missing_indicator)::model
 type(csr_matrix)::sx,sy,before_sx,before_sy,sparse
 type(feature_string),allocatable::names(:),input_names(:)
 real(dp),allocatable::x(:,:),y(:,:),before_x(:,:),before_y(:,:)
 logical,allocatable::dense(:,:)
 real(dp)::marker,query_marker
 integer::n,p,m,fit_storage,query_storage,kind,features,error_new,policy,operation,mutate,change,names_kind
 integer::input,output,i,which,width
 character(1024)::path
 character(48)::text
 logical::is_sparse,flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 read(input,*)n,p,m,fit_storage,query_storage,kind,features,error_new,policy,operation,mutate,change,names_kind
 read(input,*)marker,query_marker
 allocate(x(n,p),y(m,p))
 do i=1,n
  read(input,*)x(i,:)
 end do
 do i=1,m
  read(input,*)y(i,:)
 end do
 close(input)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 call ieee_set_halting_mode(ieee_all,.false.)
 sx=raw(x);sy=raw(y);before_sx=sx;before_sy=sy;before_x=x;before_y=y
 call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 model%missing_values=marker;model%error_on_new=error_new/=0
 if(features==1)model%features='all'
 if(features<0)model%features='invalid'
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,mod(kind,2)==0)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 if(operation==1)then
  is_sparse=policy==2.or.(policy==0.and.fit_storage==1)
  if(fit_storage==0)then
   if(is_sparse)then
    sparse=model%fit_transform_csr(x)
   else
    dense=model%fit_transform_dense(x)
   end if
  else
   if(is_sparse)then
    sparse=model%fit_transform_csr(sx)
   else
    dense=model%fit_transform_dense(sx)
   end if
  end if
 else
  if(fit_storage==0)then
   call model%fit(x)
  else
   call model%fit(sx)
  end if
  if(mutate==0)model%features='missing-only'
  if(mutate==1)model%features='all'
  if(change/=0)model%missing_values=query_marker
  is_sparse=policy==2.or.(policy==0.and.query_storage==1)
  if(query_storage==0)then
   if(is_sparse)then
    sparse=model%transform_csr(y)
   else
    dense=model%transform_dense(y)
   end if
  else
   if(is_sparse)then
    sparse=model%transform_csr(sy)
   else
    dense=model%transform_dense(sy)
   end if
  end if
 end if
 if(names_kind==0)then
  names=model%get_feature_names_out()
 else
  width=p;if(names_kind==2)width=p+1
  allocate(input_names(width))
  do i=1,width
   write(text,'(i0)')i-1;input_names(i)%text='z'//trim(text)
  end do
  names=model%get_feature_names_out(input_names)
 end if
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'MissingIndicator changed IEEE state')
 call require(all(transfer(x,[0_int64],size(x))==transfer(before_x,[0_int64],size(x))), &
  'MissingIndicator changed dense training input')
 call require(all(transfer(y,[0_int64],size(y))==transfer(before_y,[0_int64],size(y))), &
  'MissingIndicator changed dense query input')
 call require(all(sx%indptr==before_sx%indptr).and.all(sx%indices==before_sx%indices).and. &
  all(transfer(sx%data,[0_int64],size(sx%data))==transfer(before_sx%data,[0_int64],size(sx%data))), &
  'MissingIndicator changed raw CSR training input')
 call require(all(sy%indptr==before_sy%indptr).and.all(sy%indices==before_sy%indices).and. &
  all(transfer(sy%data,[0_int64],size(sy%data))==transfer(before_sy%data,[0_int64],size(sy%data))), &
  'MissingIndicator changed raw CSR query input')
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 if(is_sparse)then
  write(output,*)1,sparse%n_rows,sparse%n_cols
  write(output,*)sparse%indptr
  write(output,*)sparse%indices
  write(output,'(*(es26.17e3,1x))')sparse%data
 else
  write(output,*)0,shape(dense)
  write(output,'(*(es26.17e3,1x))')merge(1._dp,0._dp,reshape(dense,[size(dense)]))
 end if
 write(output,*)model%n_features_in_,size(model%features_)
 write(output,*)model%features_
 do i=1,size(names)
  write(output,'(a)')names(i)%text
 end do
 close(output)
contains
 function raw(a)result(s)
  real(dp),intent(in)::a(:,:)
  type(csr_matrix)::s
  integer::r,c,k,repeat,nnz
  repeat=1;if(kind==2)repeat=3
  allocate(s%indptr(size(a,1)+1),s%indices(size(a)*repeat),s%data(size(a)*repeat))
  s%n_rows=size(a,1);s%n_cols=size(a,2);k=1;s%indptr(1)=1
  do r=1,size(a,1)
   do c=size(a,2),1,-1
    if(kind==0)then
     if(a(r,c)==0)cycle
    end if
    s%indices(k)=c;s%data(k)=a(r,c);k=k+1
    if(kind==2)then
     s%indices(k:k+1)=c;s%data(k:k+1)=[-a(r,c),0._dp];k=k+2
    end if
   end do
   s%indptr(r+1)=k
  end do
  s%indices=s%indices(:k-1);s%data=s%data(:k-1)
 end function
end program
