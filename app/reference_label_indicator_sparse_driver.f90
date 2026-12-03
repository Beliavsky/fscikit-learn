program reference_label_indicator_sparse_driver
  use sklearn_label_binarization,only:label_binarizer
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(label_binarizer)::model,copy
  type(csr_matrix)::train,query,encoded,inverse
  integer(int64),allocatable::dense(:,:)
  integer,allocatable::matrix(:,:),labels(:)
  integer::fit_kind,query_kind,negative,positive,sparse_output,has_cut
  real(dp)::cut
  read(*,*) fit_kind,query_kind,negative,positive,sparse_output,has_cut,cut
  call read_csr(train);call read_csr(query)
  model%neg_label=negative;model%pos_label=positive
  select case(fit_kind)
  case(0)
    matrix=int(train%to_dense());call model%fit(matrix(:,1))
  case(1)
    matrix=int(train%to_dense());call model%fit(matrix)
  case(2)
    call model%fit(train)
  end select
  copy=model
  call emit('classes',int(model%classes_,int64));call emit('sparse_input',[int(merge(1,0,model%sparse_input_),int64)])
  call emit('type',[int(merge(1,0,model%y_type_=='multilabel-indicator'),int64)])
  if(sparse_output==1) then
    select case(fit_kind)
    case(0);encoded=model%fit_transform_csr(matrix(:,1))
    case(1);encoded=model%fit_transform_csr(matrix)
    case(2);encoded=model%fit_transform_csr(train)
    end select
    call emit_csr('fit',encoded)
    if(query_kind==2) then
      encoded=copy%transform_csr(query)
    else
      matrix=int(query%to_dense())
      if(query_kind==0) then
        encoded=copy%transform_csr(matrix(:,1))
      else
        encoded=copy%transform_csr(matrix)
      end if
    end if
    call emit_csr('query',encoded)
  else
    select case(fit_kind)
    case(0);dense=int(model%fit_transform(matrix(:,1)),int64)
    case(1);dense=int(model%fit_transform(matrix),int64)
    case(2);dense=model%fit_transform(train)
    end select
    call emit('fit',reshape(dense,[size(dense)]))
    if(query_kind==2) then
      dense=copy%transform(query)
    else
      matrix=int(query%to_dense())
      if(query_kind==0) then
        dense=int(copy%transform(matrix(:,1)),int64)
      else
        dense=int(copy%transform(matrix),int64)
      end if
    end if
    call emit('query',reshape(dense,[size(dense)]));call emit('query_shape',int(shape(dense),int64))
  end if
  if(copy%y_type_=='multilabel-indicator') then
    if(copy%sparse_input_) then
      if(sparse_output==1) then
        if(has_cut==1) then
          inverse=copy%inverse_transform_indicator_csr(encoded,cut)
        else
          inverse=copy%inverse_transform_indicator_csr(encoded)
        end if
      else
        if(has_cut==1) then
          inverse=copy%inverse_transform_indicator_csr(dense,cut)
        else
          inverse=copy%inverse_transform_indicator_csr(dense)
        end if
      end if
      call emit_csr('inverse',inverse)
    else
      if(sparse_output==1) then
        if(has_cut==1) then
          matrix=copy%inverse_transform_indicator(encoded,cut)
        else
          matrix=copy%inverse_transform_indicator(encoded)
        end if
      else
        if(has_cut==1) then
          matrix=copy%inverse_transform_indicator(dense,cut)
        else
          matrix=copy%inverse_transform_indicator(dense)
        end if
      end if
      call emit('inverse',int(reshape(matrix,[size(matrix)]),int64))
      call emit('inverse_shape',int(shape(matrix),int64))
    end if
  end if
  call model%fit([7,9,7]);call emit('refit_sparse',[int(merge(1,0,model%sparse_input_),int64)])
  call emit('owned_sparse',[int(merge(1,0,copy%sparse_input_),int64)])
  call emit_csr('input',train);call emit_csr('input_query',query)
contains
  subroutine read_csr(y)
    type(csr_matrix),intent(out)::y
    integer::nnz
    read(*,*) y%n_rows,y%n_cols,nnz
    allocate(y%indptr(y%n_rows+1),y%indices(nnz),y%data(nnz))
    read(*,*) y%indptr
    read(*,*) y%indices
    read(*,*) y%data
  end subroutine
  subroutine emit(name,values)
    character(*),intent(in)::name
    integer(int64),intent(in)::values(:)
    write(*,'(a,*(1x,i0))') name,values
  end subroutine
  subroutine emit_csr(name,y)
    character(*),intent(in)::name
    type(csr_matrix),intent(in)::y
    call emit(name//'_shape',int([y%n_rows,y%n_cols],int64))
    call emit(name//'_ptr',int(y%indptr,int64));call emit(name//'_idx',int(y%indices,int64))
    write(*,'(a,*(1x,es26.17e3))') name//'_data',y%data
  end subroutine
end program
